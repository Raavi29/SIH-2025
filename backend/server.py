# backend/server.py
"""
GreenLight backend: the API the dashboard reads.

Start it with `python -m backend`. By default it runs a simulated junction called
"demo", so nothing else is needed. Cameras are added with POST /start_stream.
"""

import asyncio
import base64
import binascii
import json
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.ai_engine import TrafficAIEngine
from backend.detector import DEFAULT_WEIGHTS, DetectorUnavailable, VehicleDetector
from backend.event_logger import EventLogger
from backend.intersection import (
    CameraIntersection,
    Intersection,
    SimulatedIntersection,
    draw_tracks,
    encode_jpeg,
)
from backend.multi_camera_manager import MultiCameraManager
from backend.traffic_analyzer import TrafficAnalyzer

HERE = Path(__file__).resolve().parent
DEMO_ID = "demo"

# =============================================================
# SETTINGS (environment variables, see README)
# =============================================================
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "GREENLIGHT_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
]
LANES_FILE = Path(os.environ.get("GREENLIGHT_LANES", HERE / "lanes.json"))
EVENTS_DB = os.environ.get("GREENLIGHT_EVENTS_DB", "data/events.db")
START_DEMO = os.environ.get("GREENLIGHT_DEMO", "1") != "0"
DASHBOARD_DIR = os.environ.get("GREENLIGHT_DASHBOARD")

# =============================================================
# STATE
# =============================================================
INTERSECTIONS: Dict[str, Intersection] = {}
CAMERAS = MultiCameraManager()
EVENTS: Optional[EventLogger] = None
_detector: Optional[VehicleDetector] = None
_detector_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global EVENTS
    EVENTS = EventLogger(EVENTS_DB)
    if START_DEMO:
        INTERSECTIONS[DEMO_ID] = SimulatedIntersection(DEMO_ID, on_event=EVENTS.log)
        INTERSECTIONS[DEMO_ID].start()
    yield
    for intersection in INTERSECTIONS.values():
        intersection.stop()
    INTERSECTIONS.clear()
    CAMERAS.stop_all()
    EVENTS.close()


APP = FastAPI(title="GreenLight AI Backend", lifespan=lifespan)


@APP.middleware("http")
async def refuse_other_sites(request: Request, call_next):
    """CORS hides answers from other websites but still runs their POSTs. Stop those here."""
    if request.method == "POST" and not _origin_allowed(request.headers):
        return JSONResponse(status_code=403, content={"error": "This website may not control the backend."})
    return await call_next(request)


APP.add_middleware(
    CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"],
)


# =============================================================
# HELPERS
# =============================================================
def _origin_allowed(headers) -> bool:
    origin = headers.get("origin")
    same_site = origin is not None and origin.split("://")[-1] == headers.get("host")
    return origin is None or same_site or origin in ALLOWED_ORIGINS


def _load_lanes(width: int, height: int) -> Dict[str, Dict]:
    """Lane polygons from lanes.json, scaled from its frame size to this picture."""
    config = json.loads(LANES_FILE.read_text())
    sx, sy = width / config["frame"][0], height / config["frame"][1]
    return {
        lane: {"poly": [[x * sx, y * sy] for x, y in polygon]}
        for lane, polygon in config["lanes"].items()
    }


def _get_detector() -> VehicleDetector:
    """Load the model once, on first use. The simulated junction never needs it."""
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = VehicleDetector()
        return _detector


def _pick(camera_id: Optional[str]) -> Intersection:
    """The camera asked for, or the first one that is running."""
    if camera_id is None:
        if not INTERSECTIONS:
            raise HTTPException(404, "No camera is running. Add one with POST /start_stream.")
        return next(iter(INTERSECTIONS.values()))
    if camera_id not in INTERSECTIONS:
        raise HTTPException(404, f"Unknown camera: {camera_id}")
    return INTERSECTIONS[camera_id]


def _analyze_still(image: np.ndarray, camera_id: str) -> Dict:
    """Detect and count the vehicles in one picture."""
    height, width = image.shape[:2]
    analyzer = TrafficAnalyzer(_load_lanes(width, height))
    engine = TrafficAIEngine(camera_id, analyzer, width, _get_detector())
    results = engine.process_frame(image, time.time())
    metrics = results["metrics"]
    vision = {
        "total": results["active_tracks"],
        "vehicle_classes": metrics["vehicle_classes"],
        "lane_counts": metrics["lane_counts"],
        "unassigned": metrics["unassigned"],
    }
    EVENTS.log({"type": "analyze_frame", "camera_id": camera_id, **vision})
    picture = base64.b64encode(encode_jpeg(draw_tracks(image, results["tracks"]))).decode()
    return {"vision": vision, "tracks": results["tracks"], "image": f"data:image/jpeg;base64,{picture}"}


def _last_video_frame(contents: bytes) -> Optional[np.ndarray]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.mp4"
        path.write_bytes(contents)
        capture = cv2.VideoCapture(str(path))
        frame = None
        while True:
            ok, current = capture.read()
            if not ok:
                break
            frame = current
        capture.release()
    return frame


def _decode_image(contents: bytes) -> Optional[np.ndarray]:
    if not contents:
        return None
    return cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)


@APP.exception_handler(DetectorUnavailable)
async def detector_unavailable(_request: Request, exc: DetectorUnavailable):
    return JSONResponse(status_code=503, content={"error": str(exc)})


@APP.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


# =============================================================
# STATUS
# =============================================================
@APP.get("/status")
def status():
    weights = Path(os.environ.get("GREENLIGHT_WEIGHTS") or DEFAULT_WEIGHTS)
    return {
        "status": "ok",
        "now": round(time.time() * 1000),
        "vision_ready": find_spec("torch") is not None and weights.exists(),
        "cameras": [
            {"id": i.camera_id, "source": i.source, "running": i.running, "error": i.error}
            for i in list(INTERSECTIONS.values())
        ],
    }


# =============================================================
# DASHBOARD DATA
# =============================================================
@APP.get("/live_data")
def live_data(camera_id: Optional[str] = None):
    """What is happening right now: counts, lights, plan, forecast, last cycles."""
    intersection = _pick(camera_id)
    with intersection.lock:
        return {
            "camera_id": intersection.camera_id,
            "source": intersection.source,
            "error": intersection.error,
            **intersection.snapshot,
            "prediction": intersection.forecast(),
            "cycle_log": list(intersection.history)[:8],
        }


@APP.get("/history")
def history(camera_id: Optional[str] = None):
    """Finished signal cycles, newest first."""
    intersection = _pick(camera_id)
    with intersection.lock:
        return {"camera_id": intersection.camera_id, "history": list(intersection.history)}


@APP.get("/predict")
def predict(camera_id: Optional[str] = None):
    """Expected traffic in the next signal cycle."""
    intersection = _pick(camera_id)
    with intersection.lock:
        return {"camera_id": intersection.camera_id, **intersection.forecast()}


@APP.get("/get_signal_plan")
def get_signal_plan(camera_id: Optional[str] = None):
    intersection = _pick(camera_id)
    keys = ("plan", "signal", "decision")
    with intersection.lock:
        return {"camera_id": intersection.camera_id,
                **{k: intersection.snapshot.get(k, {}) for k in keys}}


# =============================================================
# SINGLE PICTURES AND VIDEOS
# =============================================================
class Frame(BaseModel):
    frame: str  # data URL or plain base64


@APP.post("/upload_frame")
def upload_frame(body: Frame):
    try:
        contents = base64.b64decode(body.frame.split(",")[-1], validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "The frame is not valid base64.")
    image = _decode_image(contents)
    if image is None:
        raise HTTPException(400, "This file is not a picture the backend can read.")
    return _analyze_still(image, "upload")


@APP.post("/analyze")
def analyze(file: UploadFile = File(...), camera_id: str = "upload"):
    """A picture, or a video of which the last frame is analysed."""
    contents = file.file.read()
    image = _decode_image(contents)
    if image is None:
        image = _last_video_frame(contents)
    if image is None:
        raise HTTPException(400, "This file is not a picture or video the backend can read.")
    return _analyze_still(image, camera_id)


# =============================================================
# CAMERAS
# =============================================================
@APP.post("/start_stream")
def start_stream(camera_id: str = Form(...), source: str = Form(...)):
    """`source` is a webcam number ("0"), a video file, or an RTSP/HTTP address."""
    if camera_id in INTERSECTIONS:
        raise HTTPException(409, f'A camera called "{camera_id}" is already running.')
    detector = _get_detector()
    if not CAMERAS.add_camera(camera_id, source):
        raise HTTPException(400, f"Could not open the camera: {source}")

    frame, deadline = None, time.monotonic() + 10
    while frame is None and time.monotonic() < deadline:
        frame = CAMERAS.get_frame(camera_id)
        time.sleep(0.05)
    if frame is None:
        CAMERAS.stop_camera(camera_id)
        raise HTTPException(400, f"The camera opened but sent no picture: {source}")

    height, width = frame.shape[:2]
    intersection = CameraIntersection(
        camera_id, CAMERAS, detector, _load_lanes(width, height), width, on_event=EVENTS.log,
    )
    INTERSECTIONS[camera_id] = intersection
    intersection.start()
    EVENTS.log({"type": "start_stream", "camera_id": camera_id, "source": source})
    return {"status": "stream_started", "camera_id": camera_id, "source": source}


@APP.post("/stop_stream")
def stop_stream(camera_id: str = Form(...)):
    intersection = INTERSECTIONS.pop(camera_id, None)
    if intersection is None:
        raise HTTPException(404, f"Unknown camera: {camera_id}")
    intersection.stop()
    CAMERAS.stop_camera(camera_id)
    EVENTS.log({"type": "stop_stream", "camera_id": camera_id})
    return {"status": "stream_stopped", "camera_id": camera_id}


@APP.websocket("/ws/video/{camera_id}")
async def ws_video(websocket: WebSocket, camera_id: str):
    """Sends JPEG pictures, about ten a second."""
    if not _origin_allowed(websocket.headers):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while camera_id in INTERSECTIONS:
            picture = await run_in_threadpool(INTERSECTIONS[camera_id].jpeg)
            if picture is not None:
                await websocket.send_bytes(picture)
            await asyncio.sleep(0.1)
        await websocket.close(code=1000, reason="camera_stopped")
    except (WebSocketDisconnect, KeyError, RuntimeError):
        pass  # the viewer left, or the camera was removed between two pictures


# =============================================================
# EVENTS
# =============================================================
@APP.get("/events/recent")
def events_recent(limit: int = Query(50, ge=1, le=1000)):
    return {"events": EVENTS.query_recent(limit)}


# =============================================================
# PAGES
# =============================================================
@APP.get("/ws_viewer")
def ws_viewer_page():
    return FileResponse(HERE / "static" / "ws_viewer.html")


if DASHBOARD_DIR:  # last, so it never hides an API route
    APP.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
