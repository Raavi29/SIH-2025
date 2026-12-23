   # video_analyzer.py
"""
VideoAnalyzer - enhanced analyzer for GreenLight AI

Features included:
 - YOLOv3 detection via OpenCV DNN (fallback; replace with Ultralitycs/YOLOv8 if you prefer)
 - Centroid-based lightweight tracker for stable IDs and pixel/sec speed estimates
 - Emergency vehicle detection (label + siren color heuristic)
 - Per-lane assignment and short history
 - On-frame mini bar-graph for lane density
 - Analytics persistence to SQLite (analytics.db) (optional, enabled by save_db)
 - Optional Flask dashboard (MJPEG stream + latest stats) when Flask is installed

Usage:
    analyzer = VideoAnalyzer(..., meters_per_pixel=0.02, save_db=True, db_path="analytics.db")
    out = analyzer.process(frame, annotate=True)
    annotated = out.get("annotated_frame")
    analyzer.start_dashboard(host="0.0.0.0", port=5000)   # optional, requires Flask
"""

import cv2
import numpy as np
import json
import os
import time
import threading
import sqlite3
from collections import deque, defaultdict
from typing import Dict, List, Any, Optional, Tuple

# Optional import for dashboard. If missing, dashboard won't start.
try:
    from flask import Flask, Response, render_template_string, jsonify
    _FLASK_AVAILABLE = True
except Exception:
    _FLASK_AVAILABLE = False


# -------------------------
# Simple Centroid Tracker
# -------------------------
class CentroidTracker:
    def __init__(self, max_lost=10):
        """
        max_lost: number of frames to keep 'lost' objects before removing
        """
        self.next_object_id = 1
        self.objects: Dict[int, Tuple[int, int]] = {}            # object_id -> (cx, cy)
        self.lost: Dict[int, int] = {}               # object_id -> lost_count
        self.tracks: Dict[int, List[Tuple[float, int, int]]] = defaultdict(list)  # object_id -> list of (timestamp, cx, cy)
        self.max_lost = int(max_lost)

    def _centroid(self, bbox: List[int]) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy

    def update(self, detections: List[Dict[str, Any]], timestamp: float) -> Dict[int, int]:
        """
        detections expected to have 'bbox' as [x1,y1,x2,y2] (xyxy).
        Returns mapping detection_index -> object_id
        """
        if not detections:
            # mark all existing as lost
            for oid in list(self.objects.keys()):
                self.lost[oid] = self.lost.get(oid, 0) + 1
                if self.lost[oid] > self.max_lost:
                    self._delete_object(oid)
            return {}

        # compute centroids of detections
        det_centroids = [self._centroid(d["bbox"]) for d in detections]

        # if no existing objects, register all
        if not self.objects:
            mapping: Dict[int, int] = {}
            for i, c in enumerate(det_centroids):
                oid = self._register(c, timestamp)
                mapping[i] = oid
            return mapping

        # create cost matrix (euclidean distance)
        object_ids = list(self.objects.keys())
        obj_centroids = [self.objects[oid] for oid in object_ids]

        D = np.zeros((len(obj_centroids), len(det_centroids)), dtype=float)
        for i, oc in enumerate(obj_centroids):
            for j, dc in enumerate(det_centroids):
                D[i, j] = np.hypot(oc[0] - dc[0], oc[1] - dc[1])

        # greedy matching: for small trackers this is ok
        mapping: Dict[int, int] = {}          # det_index -> object_id
        used_rows = set()
        used_cols = set()

        # while there are possible matches
        while True:
            if D.size == 0:
                break
            i, j = np.unravel_index(np.argmin(D), D.shape)
            if np.isinf(D[i, j]):
                break
            oid = object_ids[i]
            # assign
            mapping[j] = oid
            used_rows.add(i)
            used_cols.add(j)
            # set this row/col to inf to exclude
            D[i, :] = np.inf
            D[:, j] = np.inf

        # Remaining detections -> register new objects
        for j in range(len(det_centroids)):
            if j not in mapping:
                oid = self._register(det_centroids[j], timestamp)
                mapping[j] = oid

        # Update tracked object positions and reset lost counts for matched ones
        for det_idx, oid in mapping.items():
            c = det_centroids[det_idx]
            self.objects[oid] = c
            self.tracks[oid].append((timestamp, c[0], c[1]))
            self.lost[oid] = 0

        # Any object not matched -> increment lost
        for i, oid in enumerate(object_ids):
            if i not in used_rows:
                self.lost[oid] = self.lost.get(oid, 0) + 1
                if self.lost[oid] > self.max_lost:
                    self._delete_object(oid)

        return mapping

    def _register(self, centroid: Tuple[int, int], timestamp: float) -> int:
        oid = self.next_object_id
        self.next_object_id += 1
        self.objects[oid] = centroid
        self.tracks[oid].append((timestamp, centroid[0], centroid[1]))
        self.lost[oid] = 0
        return oid

    def _delete_object(self, oid: int):
        if oid in self.objects:
            del self.objects[oid]
        if oid in self.lost:
            del self.lost[oid]
        # keep tracks for post-analysis (self.tracks left intact)

    def get_track(self, oid: int) -> List[Tuple[float, int, int]]:
        return list(self.tracks.get(oid, []))


# -------------------------
# VideoAnalyzer core
# -------------------------
class VideoAnalyzer:
    def __init__(
        self,
        lanes_file: str = "lanes.json",
        model_cfg: str = "yolov3.cfg",
        model_weights: str = "yolov3.weights",
        class_file: str = "coco.names",
        conf_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        input_size: int = 416,
        meters_per_pixel: Optional[float] = None,
        save_db: bool = True,
        db_path: str = "analytics.db",
        debug: bool = False,
    ):
        self.debug = bool(debug)
        self.conf_thresh = float(conf_thresh)
        self.nms_thresh = float(nms_thresh)
        self.input_size = int(input_size)
        self.meters_per_pixel = float(meters_per_pixel) if meters_per_pixel else None

        # YOLO files
        self.model_cfg = model_cfg
        self.model_weights = model_weights
        self.class_file = class_file

        # lanes
        self.lanes = self._load_lanes(lanes_file)

        # load classes
        self.classes: List[str] = []
        if os.path.exists(self.class_file):
            try:
                with open(self.class_file, "r") as f:
                    self.classes = [ln.strip() for ln in f.readlines() if ln.strip()]
            except Exception:
                self.classes = []

        # vehicle-ish class ids default if coco present
        self.vehicle_names = {"car", "truck", "bus", "motorbike", "bicycle", "van", "motorcycle"}
        self.vehicle_class_ids = {i for i, n in enumerate(self.classes) if n in self.vehicle_names}

        # emergency label names if present in your model
        self.emergency_names = {"ambulance", "firetruck", "fire engine", "police"}

        self.net = None
        self.output_layers: List[str] = []
        try:
            if os.path.exists(self.model_cfg) and os.path.exists(self.model_weights):
                self.net = cv2.dnn.readNetFromDarknet(self.model_cfg, self.model_weights)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.output_layers = self.net.getUnconnectedOutLayersNames()
        except Exception as e:
            if self.debug:
                print("[VideoAnalyzer][WARN] Failed to load YOLO:", e)
            self.net = None
            self.output_layers = []

        # tracker
        self.tracker = CentroidTracker(max_lost=15)

        # stats history for plotting
        self.lane_history: Dict[str, deque] = {lid: deque(maxlen=64) for lid in self.lanes.keys()}
        self.total_history: deque = deque(maxlen=64)

        # DB
        self.save_db = bool(save_db)
        self.db_path = db_path
        if self.save_db:
            self._init_db()

        # dashboard frame buffer
        self._last_frame = None
        self._frame_lock = threading.Lock()

        # dashboard server thread handle
        self._dashboard_thread = None
        self._flask_app = None

        # throttles
        self._db_frame_skip = 3   # save every Nth frame to reduce IO
        self._frame_count = 0

    # -------------------------
    # Lanes loader
    # -------------------------
    def _load_lanes(self, lanes_file) -> Dict[str, List[Tuple[int,int]]]:
        if not os.path.exists(lanes_file):
            return {}
        try:
            with open(lanes_file, "r") as f:
                data = json.load(f)
        except Exception:
            return {}

        lanes: Dict[str, List[Tuple[int,int]]] = {}
        if isinstance(data, dict):
            for lid, info in data.items():
                if isinstance(info, dict) and "poly" in info:
                    lanes[str(lid)] = [tuple(map(int, p)) for p in info["poly"]]
                elif isinstance(info, list):
                    lanes[str(lid)] = [tuple(map(int, p)) for p in info]
        elif isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, dict) and "lane_id" in item and "poly" in item:
                    lanes[item["lane_id"]] = [tuple(map(int, p)) for p in item["poly"]]
        return lanes

    # -------------------------
    # SQLite DB
    # -------------------------
    def _init_db(self):
        try:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            cur = self._conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT,
                    total_vehicles INTEGER,
                    avg_speed_px_s REAL,
                    lane_counts TEXT,
                    emergency_flag INTEGER,
                    decision TEXT
                )
            """)
            self._conn.commit()
        except Exception as e:
            if self.debug:
                print("[VideoAnalyzer][WARN] DB init failed:", e)
            self._conn = None
            self.save_db = False

    def _save_db(self, total, avg_speed, lane_counts, emergency_flag, decision):
        if not self.save_db or not hasattr(self, "_conn") or self._conn is None:
            return
        try:
            cur = self._conn.cursor()
            cur.execute("INSERT INTO stats (ts, total_vehicles, avg_speed_px_s, lane_counts, emergency_flag, decision) VALUES (?, ?, ?, ?, ?, ?)",
                        (time.strftime("%Y-%m-%d %H:%M:%S"), int(total), float(avg_speed), json.dumps(lane_counts), int(bool(emergency_flag)), str(decision)))
            self._conn.commit()
        except Exception as e:
            if self.debug:
                print("[VideoAnalyzer][WARN] DB insert failed:", e)

    # -------------------------
    # Detection
    # -------------------------
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Returns list of detections with canonical form:
          { "bbox":[x1,y1,x2,y2], "confidence":float, "label":str, "class_id":int }
        """
        if frame is None or self.net is None:
            return []

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        boxes: List[List[int]] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        for out in outs:
            for det in out:
                scores = det[5:]
                if scores.size == 0:
                    continue
                cls = int(np.argmax(scores))
                conf = float(scores[cls]) if len(scores) > cls else float(np.max(scores))
                if conf < self.conf_thresh:
                    continue
                # only care about vehicle-like classes
                if self.vehicle_class_ids and cls not in self.vehicle_class_ids:
                    continue

                cx, cy, bw, bh = det[0:4] * np.array([w, h, w, h])
                x1 = int(cx - bw/2)
                y1 = int(cy - bh/2)
                x2 = int(x1 + bw)
                y2 = int(y1 + bh)

                boxes.append([x1, y1, x2, y2])
                confidences.append(conf)
                class_ids.append(cls)

        # NMS
        idxs = []
        try:
            if boxes:
                idxs = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.nms_thresh)
                idxs = np.array(idxs).flatten() if len(idxs) else []
        except Exception:
            idxs = []

        dets: List[Dict[str, Any]] = []
        for i in idxs:
            try:
                x1, y1, x2, y2 = boxes[int(i)]
                cls = int(class_ids[int(i)])
                dets.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(confidences[int(i)]),
                    "label": self.classes[cls] if 0 <= cls < len(self.classes) else str(cls),
                    "class_id": cls
                })
            except Exception:
                continue
        return dets

    # -------------------------
    # Emergency detection
    # -------------------------
    def detect_emergency_heuristic(self, frame: np.ndarray, det: Dict[str, Any]) -> bool:
        """
        Heuristic: within top 35% of bbox, check for alternating strong red/blue pixels.
        Returns True if siren-color pattern found.
        """
        try:
            x1, y1, x2, y2 = det["bbox"]
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            top_h = max(1, int(h * 0.35))
            roi = frame[max(0, y1):min(y2, y1 + top_h), max(0, x1):min(x2, x2)]

            if roi is None or roi.size == 0:
                return False

            # convert to HSV and detect red/blue saturation
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # red masks (two ranges)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])
            mask_r1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask_r2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask_red = cv2.bitwise_or(mask_r1, mask_r2)
            # blue mask
            lower_blue = np.array([90, 80, 60])
            upper_blue = np.array([140, 255, 255])
            mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

            # compute ratio
            red_ratio = np.count_nonzero(mask_red) / float(mask_red.size)
            blue_ratio = np.count_nonzero(mask_blue) / float(mask_blue.size)

            # threshold heuristics - tuned conservative
            if red_ratio > 0.03 or blue_ratio > 0.03:
                return True
        except Exception:
            return False
        return False

    def is_emergency(self, det: Dict[str, Any], frame: np.ndarray) -> bool:
        # 1) label-based detection
        label = str(det.get("label", "")).lower()
        for e in self.emergency_names:
            if e in label:
                return True
        # 2) color heuristic
        return self.detect_emergency_heuristic(frame, det)

    # -------------------------
    # Speed estimation (px/sec)
    # -------------------------
    def estimate_speeds(self, mapping: Dict[int, int], detections: List[Dict[str, Any]], timestamp: float) -> Dict[int, float]:
        """
        mapping: det_index -> object_id
        detections: list of det dicts (with bbox)
        returns mapping det_index -> speed_px_s (float)
        """
        out_speeds: Dict[int, float] = {}
        for det_idx, oid in mapping.items():
            # get track for oid
            track = self.tracker.get_track(oid)  # list of (ts, x, y)
            if len(track) < 2:
                out_speeds[det_idx] = 0.0
                continue
            # use last two points
            t1, x1, y1 = track[-2]
            t2, x2, y2 = track[-1]
            dt = max(1e-6, (t2 - t1))
            dist = np.hypot(x2 - x1, y2 - y1)
            speed_px_s = dist / dt
            out_speeds[det_idx] = speed_px_s
        return out_speeds

    # -------------------------
    # Draw graph + annotate
    # -------------------------
    def _draw_density_graph(self, frame: np.ndarray, lane_counts: Dict[str, int]):
        """
        Draw a small bar graph (right-side) showing counts for each lane and short sparkline history.
        """
        h, w = frame.shape[:2]
        graph_w = 220
        graph_h = 120
        pad = 10
        gx = w - graph_w - pad
        gy = pad

        # background
        cv2.rectangle(frame, (gx, gy), (gx + graph_w, gy + graph_h), (30, 30, 30), -1)
        cv2.rectangle(frame, (gx, gy), (gx + graph_w, gy + graph_h), (80, 80, 80), 1)

        lane_ids = list(self.lanes.keys())
        n = len(lane_ids) if lane_ids else 1
        bw = (graph_w - 2 * pad) // max(1, n)
        # compute max_count across histories for normalization
        max_count = 1
        try:
            max_count = max(max(self.lane_history[lid]) if self.lane_history[lid] else 1 for lid in lane_ids) if lane_ids else 1
        except Exception:
            max_count = 1

        for i, lid in enumerate(lane_ids):
            cnt = int(lane_counts.get(lid, 0))
            bx = gx + pad + i * bw
            by = gy + graph_h - pad
            # scale height
            hbar = int((cnt / max(1, max_count)) * (graph_h - 2 * pad))
            cv2.rectangle(frame, (bx, by - hbar), (bx + bw - 6, by), (0, 180, 255), -1)
            cv2.putText(frame, f"{lid}:{cnt}", (bx, gy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

            # sparkline for history (last up to 20)
            hist = list(self.lane_history.get(lid, []))
            if hist:
                xs = []
                ys = []
                sl_w = bw - 6
                hist_slice = hist[-20:]
                for k, val in enumerate(hist_slice):
                    xs.append(bx + int((k / max(1, len(hist_slice) - 1)) * sl_w))
                    ys.append(by - int((val / max(1, max_count)) * (graph_h - 2 * pad)))
                for a in range(len(xs) - 1):
                    cv2.line(frame, (xs[a], ys[a]), (xs[a + 1], ys[a + 1]), (200, 200, 200), 1)

        # title
        cv2.putText(frame, "Lane Density", (gx + pad, gy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # -------------------------
    # Public: process frame
    # -------------------------
    def process(self, frame: np.ndarray, annotate: bool = True) -> Dict[str, Any]:
        """
        Main processing function:
            returns dict with keys:
              - detections: list of dets (bbox xyxy, label, confidence)
              - lane_counts: dict
              - avg_speed_px_s: float
              - emergency_flag: bool
              - decision: str
              - annotated_frame: (if annotate=True)
        """
        res = {
            "detections": [], "lane_counts": {}, "avg_speed_px_s": 0.0,
            "emergency_flag": False, "decision": "normal", "annotated_frame": None
        }
        if frame is None:
            return res

        ts = time.time()
        dets = self.detect(frame)
        # convert bbox to xyxy canonical key used by tracker (already xyxy from detection)
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            d["bbox_xyxy"] = [int(x1), int(y1), int(x2), int(y2)]

        # tracker update expects detections list with 'bbox' xyxy
        tmp_for_tracker = []
        for d in dets:
            tmp_for_tracker.append({"bbox": d["bbox_xyxy"]})

        mapping = self.tracker.update(tmp_for_tracker, ts)  # mapping: det_index -> object_id

        # attach object ids and compute speeds
        speeds = self.estimate_speeds(mapping, tmp_for_tracker, ts)

        total_speed = 0.0
        speed_count = 0
        emergency_found = False

        # prepare lane counts
        lane_counts: Dict[str, int] = {lid: 0 for lid in self.lanes.keys()}

        for idx, d in enumerate(dets):
            det_bbox = d["bbox_xyxy"]
            d["bbox"] = det_bbox
            # label/class already present
            if idx in mapping:
                d["object_id"] = mapping[idx]
                sp = speeds.get(idx, 0.0)
                d["speed_px_s"] = float(sp)
                total_speed += sp
                speed_count += 1
            else:
                d["object_id"] = None
                d["speed_px_s"] = 0.0

            # assign lane by centroid
            cx = int((det_bbox[0] + det_bbox[2]) / 2)
            cy = int((det_bbox[1] + det_bbox[3]) / 2)
            assigned = False
            for lid, poly in self.lanes.items():
                if len(poly) < 3:
                    continue
                if cv2.pointPolygonTest(np.array(poly, dtype=np.int32), (cx, cy), False) >= 0:
                    d["lane"] = lid
                    lane_counts[lid] += 1
                    assigned = True
                    break
            if not assigned:
                d["lane"] = None

            # emergency detection
            try:
                if self.is_emergency(d, frame):
                    d["emergency"] = True
                    emergency_found = True
                else:
                    d["emergency"] = False
            except Exception:
                d["emergency"] = False

        # avg speed
        avg_speed = float(total_speed / max(1, speed_count)) if speed_count > 0 else 0.0

        # update history
        self.total_history.append(len(dets))
        for lid in self.lanes.keys():
            self.lane_history[lid].append(lane_counts.get(lid, 0))

        # decision logic: choose lane with highest count unless emergency present
        decision = "normal"
        if emergency_found:
            decision = "emergency_hold"
        else:
            # choose lane with max count
            if lane_counts:
                # choose lane id string or keep "normal" if zero counts
                try:
                    decision = max(lane_counts.keys(), key=lambda k: lane_counts[k])
                except Exception:
                    decision = "normal"

        # save to DB every N frames
        self._frame_count += 1
        if self._frame_count % max(1, self._db_frame_skip) == 0:
            try:
                self._save_db(len(dets), avg_speed, lane_counts, emergency_found, decision)
            except Exception:
                pass

        # annotate if requested
        annotated = None
        if annotate:
            annotated = frame.copy()
            # draw lanes filled lightly and polygon outlines
            try:
                overlay = annotated.copy()
                for lid, poly in self.lanes.items():
                    pts = np.array(poly, dtype=np.int32)
                    # color determined by current lane count
                    cnt = lane_counts.get(lid, 0)
                    if cnt <= 2:
                        color = (0, 200, 0)
                    elif cnt <= 6:
                        color = (0, 200, 200)
                    else:
                        color = (0, 0, 200)
                    try:
                        cv2.fillPoly(overlay, [pts], color)
                    except Exception:
                        pass
                    try:
                        cv2.polylines(annotated, [pts], True, (200,200,200), 2)
                        # centroid text
                        M = cv2.moments(pts)
                        if M.get("m00", 0) != 0:
                            cx = int(M["m10"]/M["m00"])
                            cy = int(M["m01"]/M["m00"])
                        else:
                            cx, cy = poly[0]
                        cv2.putText(overlay, f"{lid}:{lane_counts.get(lid,0)}", (cx-30, cy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    except Exception:
                        pass
                annotated = cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0)
            except Exception:
                annotated = frame.copy()

            # draw detections and labels + speed + emergency tag
            for d in dets:
                try:
                    x1, y1, x2, y2 = d["bbox"]
                    color = (0, 255, 0) if not d.get("emergency") else (0, 0, 255)
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 2)
                    label = d.get("label", "obj")
                    conf = d.get("confidence", 0.0)
                    oid = d.get("object_id") or 0
                    speed = d.get("speed_px_s", 0.0)
                    txt = f"{label} id:{oid} {conf:.2f} {int(speed)}px/s"
                    # draw text background for readability
                    cv2.putText(annotated, txt, (x1, max(0, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 2)
                    if d.get("emergency"):
                        cv2.putText(annotated, "EMERGENCY", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                except Exception:
                    pass

            # draw small density graph
            try:
                self._draw_density_graph(annotated, lane_counts)
            except Exception:
                pass

            # draw top-left stats
            try:
                cv2.putText(annotated, f"Total: {len(dets)}  AvgSpd(px/s): {avg_speed:.1f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                cv2.putText(annotated, f"Decision: {decision}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2)
            except Exception:
                pass

            # store last frame for dashboard
            with self._frame_lock:
                try:
                    self._last_frame = annotated.copy()
                except Exception:
                    self._last_frame = annotated

        # prepare output
        res["detections"] = dets
        res["lane_counts"] = lane_counts
        res["avg_speed_px_s"] = avg_speed
        res["emergency_flag"] = bool(emergency_found)
        res["decision"] = decision
        res["annotated_frame"] = annotated

        return res

    # -------------------------
    # Dashboard (optional)
    # -------------------------
    def start_dashboard(self, host="0.0.0.0", port=5000, threaded=True):
        """
        Start a simple Flask server to serve latest frame and stats.
        Requires Flask installed in environment.
        """
        if not _FLASK_AVAILABLE:
            raise RuntimeError("Flask not available. Install with `pip install flask` to use dashboard.")

        if self._dashboard_thread and self._dashboard_thread.is_alive():
            return  # already running

        app = Flask(__name__)
        self._flask_app = app

        @app.route("/")
        def index():
            # latest stats from DB or memory
            latest = {"total": self.total_history[-1] if self.total_history else 0,
                      "lane_counts": {lid: (self.lane_history[lid][-1] if self.lane_history[lid] else 0) for lid in self.lanes},
                      "avg_history_total": list(self.total_history)}
            html = """
            <html><head><title>GreenLightAI Dashboard</title></head>
            <body>
            <h2>GreenLightAI - Live Stats</h2>
            <div id="stats">
              <pre>{{ stats_json }}</pre>
            </div>
            <img src="/stream" />
            </body></html>
            """
            return render_template_string(html, stats_json=json.dumps(latest, indent=2))

        def gen_mjpeg():
            while True:
                frame = None
                with self._frame_lock:
                    if self._last_frame is not None:
                        frame = self._last_frame.copy()
                if frame is None:
                    time.sleep(0.05)
                    continue
                try:
                    ret, jpg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if not ret:
                        continue
                    b = jpg.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'Content-Length: ' + f"{len(b)}".encode() + b'\r\n\r\n' + b + b'\r\n')
                except Exception:
                    time.sleep(0.05)

        @app.route("/stream")
        def stream():
            return Response(gen_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')

        def run_app():
            app.run(host=host, port=port, threaded=threaded, debug=False)

        t = threading.Thread(target=run_app, daemon=True)
        t.start()
        self._dashboard_thread = t

    # -------------------------
    # Close DB
    # -------------------------
    def close(self):
        try:
            if hasattr(self, "_conn") and self._conn:
                self._conn.close()
        except Exception:
            pass
