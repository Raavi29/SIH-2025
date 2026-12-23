# backend/ai_engine.py
"""
Turns camera frames into the numbers the signal decisions need.

  frame -> VehicleDetector -> DeepSortTracker -> TrafficAnalyzer (lanes) -> metrics

The simulated junction already knows where its vehicles are, so it skips the first
two steps and calls TrafficAIEngine.process_tracks() directly.
"""

import math
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.detector import VehicleDetector
from backend.traffic_analyzer import EMERGENCY_WORDS, TrafficAnalyzer


# ---------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------

def bbox_center(b):
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    inter = w * h
    area1 = (a[2] - a[0]) * (a[3] - a[1])
    area2 = (b[2] - b[0]) * (b[3] - b[1])
    denom = area1 + area2 - inter
    if denom <= 0:
        return 0
    return inter / denom


# ---------------------------------------------------------
# Simple Kalman Filter
# ---------------------------------------------------------

class SimpleKalman:
    def __init__(self, x=0, y=0, vx=0, vy=0):
        self.x = np.array([x, y, vx, vy], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 10
        self.Q = np.eye(4, dtype=np.float32) * 0.01
        self.R = np.eye(2, dtype=np.float32) * 1.0

        self.H = np.zeros((2, 4), dtype=np.float32)
        self.H[0, 0] = 1
        self.H[1, 1] = 1

    def predict(self, dt):
        F = np.eye(4, dtype=np.float32)
        F[0, 2] = dt
        F[1, 3] = dt

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy()

    def update(self, mx, my):
        z = np.array([mx, my], dtype=np.float32)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S + 1e-6)
        y = z - (self.H @ self.x)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

    def get_state(self):
        return self.x.copy()


# ---------------------------------------------------------
# Track Object
# ---------------------------------------------------------

class Track:
    def __init__(self, track_id, bbox, class_name, conf, ts):
        self.id = track_id
        self.bbox = bbox
        self.class_name = class_name
        self.confidence = conf

        cx, cy = bbox_center(bbox)
        self.kf = SimpleKalman(cx, cy, 0, 0)
        self.last_center = (cx, cy)
        self.velocity = (0, 0)

        self.last_update_ts = ts
        self.time_since_update = 0
        self.hits = 1
        self.age = 1

    def predict(self, dt):
        st = self.kf.predict(dt)
        self.last_center = (st[0], st[1])
        self.time_since_update += 1
        self.age += 1

    def update(self, bbox, class_name, conf, ts):
        cx, cy = bbox_center(bbox)
        self.kf.update(cx, cy)
        st = self.kf.get_state()

        self.velocity = (st[2], st[3])
        self.last_center = (st[0], st[1])
        self.bbox = bbox
        self.class_name = class_name
        self.confidence = conf

        self.last_update_ts = ts
        self.time_since_update = 0
        self.hits += 1


# ---------------------------------------------------------
# DeepSORT-like Tracker (IOU only)
# ---------------------------------------------------------

class DeepSortTracker:
    def __init__(self, max_age=30):
        self.max_age = max_age
        self.tracks: List[Track] = []
        self.next_id = 1

    def predict(self, dt):
        for t in self.tracks:
            t.predict(dt)

    def update(self, detections, ts):
        if len(detections) == 0:
            self._prune()
            return

        T = len(self.tracks)
        D = len(detections)

        if T == 0:
            for det in detections:
                self._create(det, ts)
            return

        cost = np.zeros((T, D))
        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(detections):
                cost[i, j] = 1 - iou(tr.bbox, d["bbox"])

        r, c = linear_sum_assignment(cost)

        matched = []
        unmatched_dets = set(range(D))

        for a, b in zip(r, c):
            if cost[a, b] < 0.7:
                matched.append((a, b))
                unmatched_dets.discard(b)

        for a, b in matched:
            tr = self.tracks[a]
            det = detections[b]
            tr.update(det["bbox"], det["class_name"], det["confidence"], ts)

        for d in unmatched_dets:
            self._create(detections[d], ts)

        self._prune()

    def _create(self, det, ts):
        tr = Track(self.next_id, det["bbox"], det["class_name"], det["confidence"], ts)
        self.tracks.append(tr)
        self.next_id += 1

    def _prune(self):
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

    def get_active_tracks(self):
        return [t for t in self.tracks if t.time_since_update == 0]


# ---------------------------------------------------------
# TrafficAIEngine (one per camera)
# ---------------------------------------------------------

class TrafficAIEngine:
    """
    process_frame() / process_tracks() return:
      tracks             vehicles in view: id, class, bbox, speed_px_s, lane
      active_tracks      how many there are
      priority_vehicles  emergency vehicles and the lane they are in
      metrics            lane_counts, queue_lengths, average_speeds, wait_times,
                         vehicle_classes, unassigned (vehicles outside every lane)
    """

    def __init__(self, camera_id: str, analyzer: TrafficAnalyzer, frame_width: int,
                 detector: Optional[VehicleDetector] = None):
        self.camera_id = camera_id
        self.analyzer = analyzer
        self.detector = detector
        self.tracker = DeepSortTracker()
        # Slower than this counts as standing in the queue.
        self.stopped_px_s = 0.012 * frame_width
        self._last_ts: Optional[float] = None
        self._stopped_since: Dict[int, float] = {}

    def process_frame(self, frame: np.ndarray, ts: float) -> Dict:
        if self.detector is None:
            raise RuntimeError("This engine was created without a detector")
        detections = self.detector.detect(frame)
        dt = 1 / 30 if self._last_ts is None else max(1e-3, ts - self._last_ts)
        self._last_ts = ts
        self.tracker.predict(dt)
        self.tracker.update(detections, ts)
        tracks = [
            {
                "id": track.id,
                "class_name": track.class_name,
                "confidence": float(track.confidence),
                "bbox": [float(v) for v in track.bbox],
                "speed_px_s": float(math.hypot(*track.velocity)),
            }
            for track in self.tracker.get_active_tracks()
        ]
        return self.process_tracks(tracks, ts)

    def process_tracks(self, tracks: List[Dict], ts: float) -> Dict:
        lane_stats = self.analyzer.analyze(tracks)["lane_stats"]

        lane_of = {
            vehicle["id"]: lane
            for lane, info in lane_stats.items()
            for vehicle in info["vehicles"]
        }
        classes: Dict[str, int] = defaultdict(int)
        priority = []
        for track in tracks:
            track["lane"] = lane_of.get(track["id"])
            classes[track["class_name"]] += 1
            if any(word in track["class_name"].lower() for word in EMERGENCY_WORDS):
                priority.append({"id": track["id"], "class": track["class_name"], "lane": track["lane"]})

        waits = self._update_waits(tracks, ts)
        queues = {lane: 0 for lane in lane_stats}
        lane_waits: Dict[str, List[float]] = {lane: [] for lane in lane_stats}
        lane_speeds: Dict[str, List[float]] = {lane: [] for lane in lane_stats}
        for track in tracks:
            lane = track["lane"]
            if lane is None:
                continue
            lane_speeds[lane].append(track["speed_px_s"])
            if track["id"] in waits:
                queues[lane] += 1
                lane_waits[lane].append(waits[track["id"]])

        in_lanes = [track["speed_px_s"] for track in tracks if track["lane"] is not None]
        return {
            "tracks": tracks,
            "active_tracks": len(tracks),
            "priority_vehicles": priority,
            "metrics": {
                "lane_counts": {lane: info["vehicle_count"] for lane, info in lane_stats.items()},
                "queue_lengths": queues,
                "average_speeds": {
                    "average": _mean(in_lanes),
                    **{lane: _mean(values) for lane, values in lane_speeds.items()},
                },
                "wait_times": {
                    "average_wait": _mean([w for values in lane_waits.values() for w in values]),
                    **{lane: _mean(values) for lane, values in lane_waits.items()},
                },
                "vehicle_classes": dict(classes),
                "unassigned": sum(track["lane"] is None for track in tracks),
            },
        }

    def _update_waits(self, tracks: List[Dict], ts: float) -> Dict[int, float]:
        """Seconds each stopped vehicle has been standing still."""
        stopped = {t["id"] for t in tracks if t["speed_px_s"] < self.stopped_px_s}
        self._stopped_since = {i: self._stopped_since.get(i, ts) for i in stopped}
        return {i: ts - since for i, since in self._stopped_since.items()}


def _mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 1) if values else 0.0
