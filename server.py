# backend/server.py
"""
FastAPI server that wires the current AI and decision engines together.

Key changes vs the legacy server:
- Uses `TrafficAIEngine` and `TrafficDecisionEngine` from the current codebase
- Handles per-camera engine instances with lazy initialization
- Converts AI results into decision-engine friendly traffic state
- Adds safe fallbacks to avoid hard 500s when models are unavailable
"""

import asyncio
import base64
import json
import os
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Ensure project root is on sys.path when run as script
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai_engine import TrafficAIEngine
from backend.decision_engine import SignalPhase, TrafficDecisionEngine
from backend.event_logger import EventLogger
from backend.multi_camera_manager import MultiCameraManager
from backend.traffic_analyzer import TrafficAnalyzer

# =============================================================
# FASTAPI SETUP
# =============================================================
APP = FastAPI(title="GreenLight AI Backend")

APP.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================
# GLOBAL STATE
# =============================================================
AI_ENGINES: Dict[str, TrafficAIEngine] = {}
DECISION_ENGINES: Dict[str, TrafficDecisionEngine] = {}
TRAFFIC_ANALYZER: Optional[TrafficAnalyzer] = None
EVENT_LOGGER: Optional[EventLogger] = None
CAMERA_MANAGER: Optional[MultiCameraManager] = None
LATEST_FRAMES: Dict[str, Dict] = {}


# =============================================================
# HELPERS
# =============================================================
def _store_latest_frame(camera_id: str, img_bytes: bytes):
    """Keep a recent JPEG per camera for quick status/debug."""
    try:
        LATEST_FRAMES[camera_id] = {
            "b64": base64.b64encode(img_bytes).decode("ascii"),
            "ts": time.time(),
        }
    except Exception:
        pass


def _get_lanes_config() -> Dict:
    """Load lanes.json from common locations."""
    for p in ["backend/lanes.json", "lanes.json", "backend/lanes/lanes.json"]:
        if os.path.exists(p):
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except Exception:
                return {}
    return {}


def _ensure_engines(camera_id: str, frame_shape: Tuple[int, int, int]):
    """Lazily create per-camera AI + decision engines."""
    h, w = frame_shape[:2]

    if camera_id not in AI_ENGINES:
        AI_ENGINES[camera_id] = TrafficAIEngine(
            camera_id=camera_id,
            frame_width=w,
            frame_height=h,
            model_path="models/yolov8m.pt",
            use_redis=False,  # keep runtime simpler by default
        )

    if camera_id not in DECISION_ENGINES:
        DECISION_ENGINES[camera_id] = TrafficDecisionEngine(
            intersection_ids=[camera_id],
            use_rl=False,  # deterministic, no RL training on the server path
            use_database=False,
        )


def _results_to_traffic_state(camera_id: str, results: Dict) -> Dict:
    """
    Convert AI engine output into the shape expected by TrafficDecisionEngine.
    We use light heuristics so the decision layer can operate without SUMO data.
    """
    metrics = results.get("metrics", {}) or {}
    lane_counts = metrics.get("lane_counts", {}) or {}
    queue_lengths = metrics.get("queue_lengths", {}) or {}
    avg_speed = metrics.get("average_speeds", {}).get("average", 0.0)
    wait_info = metrics.get("wait_times", {}) or {}
    avg_wait = wait_info.get("average_wait", 0.0)

    lane_densities = {lid: min(1.0, count / 10.0) for lid, count in lane_counts.items()}
    lane_queues = {lid: int(queue_lengths.get(lid, 0)) for lid in lane_counts.keys()}
    lane_speeds = {lid: float(avg_speed) for lid in lane_counts.keys()}
    waiting_times = {lid: float(avg_wait) for lid in lane_counts.keys()}

    return {
        "lane_densities": lane_densities,
        "lane_queues": lane_queues,
        "lane_speeds": lane_speeds,
        "waiting_times": waiting_times,
        "priority_vehicles": results.get("priority_vehicles", []),
        "current_phase": SignalPhase.NORTH_SOUTH_GREEN,
        "phase_elapsed_time": 0.0,
        "pedestrian_demand": False,
    }


def _draw_overlays(frame: np.ndarray, tracks: list, decision: Dict) -> np.ndarray:
    """Minimal visualization for debugging/websocket streaming."""
    img = frame.copy()
    for tr in tracks or []:
        bbox = tr.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{tr.get('id','?')}|{tr.get('class','?')}"
        cv2.putText(img, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if decision:
        cv2.putText(
            img,
            f"Decision: {decision.get('signal_timing', {}).get('phase', '') or decision.get('action', '')}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )
    return img


def _safe_decision(camera_id: str, results: Dict) -> Dict:
    """Guarded call into the decision engine."""
    try:
        engine = DECISION_ENGINES.get(camera_id)
        if engine is None:
            raise RuntimeError("Decision engine not initialized")

        traffic_state = _results_to_traffic_state(camera_id, results)
        decision = engine.process_intersection(camera_id, traffic_state)
        return decision or {"action": "no_change", "reason": "empty_decision"}
    except Exception as exc:
        print(f"[DecisionEngine] ERROR for {camera_id}: {exc}")
        return {
            "action": "no_change",
            "reason": f"decision_error:{type(exc).__name__}",
            "meta": {"fallback": True},
        }


def _normalize_for_json(obj):
    """Ensure numpy types serialize cleanly."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _normalize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_for_json(v) for v in obj]
    return obj


def _process_single_frame(frame: np.ndarray, camera_id: str) -> Dict:
    """Run AI + decision stack on a single frame."""
    _ensure_engines(camera_id, frame.shape)
    ai_engine = AI_ENGINES[camera_id]

    results = ai_engine.process_frame(frame)
    decision = _safe_decision(camera_id, results)

    EVENT_LOGGER.log(
        {
            "type": "analyze_frame",
            "camera_id": camera_id,
            "detections": results.get("active_tracks", 0),
            "decision": decision,
            "ts": time.time(),
        }
    )

    return {"ai": results, "decision": decision}


# =============================================================
# STARTUP
# =============================================================
@APP.on_event("startup")
async def startup_event():
    global TRAFFIC_ANALYZER, EVENT_LOGGER, CAMERA_MANAGER

    print("[SERVER] Starting backend...")

    lanes = _get_lanes_config()
    TRAFFIC_ANALYZER = TrafficAnalyzer(lanes)
    EVENT_LOGGER = EventLogger()
    CAMERA_MANAGER = MultiCameraManager()
    CAMERA_MANAGER._on_frame = lambda cam_id, b: _store_latest_frame(cam_id, b)

    print("[SERVER] Backend initialized.")


# =============================================================
# HEALTH
# =============================================================
@APP.get("/health")
async def health():
    return {"status": "ok", "cameras": list(AI_ENGINES.keys())}


# =============================================================
# ANALYZE (IMAGE + VIDEO)
# =============================================================
@APP.post("/analyze")
async def analyze(file: UploadFile = File(...), camera_id: str = "cam_default"):
    try:
        contents = await file.read()
        image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)

        # IMAGE PATH
        if image is not None:
            out = _process_single_frame(image, camera_id)
            drawn = _draw_overlays(image, out["ai"].get("tracks", []), out["decision"])
            ok, jpeg = cv2.imencode(".jpg", drawn)
            final_b64 = base64.b64encode(jpeg.tobytes()).decode() if ok else None

            resp = {
                "results": _normalize_for_json(out),
                "final_frame_b64": final_b64,
            }
            return resp

        # VIDEO PATH (process last frame for summary)
        temp_path = f"temp_{camera_id}.mp4"
        with open(temp_path, "wb") as f:
            f.write(contents)

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return JSONResponse(status_code=400, content={"error": "Could not open video"})

        last_frame = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame = frame

        cap.release()
        os.remove(temp_path)

        if last_frame is None:
            return JSONResponse(status_code=400, content={"error": "Empty video"})

        out = _process_single_frame(last_frame, camera_id)
        drawn = _draw_overlays(last_frame, out["ai"].get("tracks", []), out["decision"])
        ok, jpeg = cv2.imencode(".jpg", drawn)
        final_b64 = base64.b64encode(jpeg.tobytes()).decode() if ok else None

        resp = {
            "results": _normalize_for_json(out),
            "final_frame_b64": final_b64,
        }
        return resp

    except Exception as exc:
        print("[/analyze] ERROR:", exc)
        return JSONResponse(status_code=500, content={"error": str(exc)})


# =============================================================
# STREAM CONTROL
# =============================================================
@APP.post("/start_stream")
async def start_stream(camera_id: str = Form(...), source: str = Form(...)):
    ok = CAMERA_MANAGER.add_camera(camera_id, source)
    if not ok:
        return JSONResponse(
            status_code=400,
            content={"error": "Camera failed to start or already exists"},
        )

    EVENT_LOGGER.log(
        {
            "type": "start_stream",
            "camera_id": camera_id,
            "source": source,
            "ts": time.time(),
        }
    )
    return {"status": "stream_started", "camera_id": camera_id, "source": source}


@APP.post("/stop_stream")
async def stop_stream(camera_id: str = Form(...)):
    ok = CAMERA_MANAGER.stop_camera(camera_id)
    if not ok:
        return JSONResponse(status_code=404, content={"error": "Camera not found"})

    EVENT_LOGGER.log({"type": "stop_stream", "camera_id": camera_id, "ts": time.time()})
    return {"status": "stream_stopped", "camera_id": camera_id}


# =============================================================
# LIVE STATUS
# =============================================================
@APP.get("/live_status")
async def live_status():
    cams = {}
    for cid in CAMERA_MANAGER.list_cameras():
        cams[cid] = {
            "status": "running" if CAMERA_MANAGER.is_running(cid) else "stopped",
            "last_frame_ts": LATEST_FRAMES.get(cid, {}).get("ts"),
        }
    return {"cameras": cams, "now": time.time()}


# =============================================================
# WEBSOCKET STREAM (PROCESSED FRAMES)
# =============================================================
@APP.websocket("/ws/video/{camera_id}")
async def ws_video(websocket: WebSocket, camera_id: str):
    await websocket.accept()

    if camera_id not in CAMERA_MANAGER.cameras:
        await websocket.send_json({"error": "camera_not_found"})
        await websocket.close()
        return

    try:
        while True:
            frame = CAMERA_MANAGER.get_frame(camera_id)
            if frame is None:
                await asyncio.sleep(0.03)
                continue

            out = _process_single_frame(frame, camera_id)
            drawn = _draw_overlays(frame, out["ai"].get("tracks", []), out["decision"])

            ok, jpeg = cv2.imencode(".jpg", drawn)
            if not ok:
                await asyncio.sleep(0.03)
                continue

            await websocket.send_bytes(jpeg.tobytes())
            await asyncio.sleep(0.03)

    except WebSocketDisconnect:
        print("[WS] Disconnected:", camera_id)


# =============================================================
# EVENTS
# =============================================================
@APP.get("/events/recent")
async def events_recent(limit: int = Query(50, ge=1, le=1000)):
    return {"events": EVENT_LOGGER.query_recent(limit)}


# =============================================================
# WS VIEWER PAGE
# =============================================================
@APP.get("/ws_viewer")
async def ws_viewer_page():
    return FileResponse("frontend/ws_viewer.html")
