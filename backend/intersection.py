# backend/intersection.py
"""
Runs one junction: traffic in, signal decisions out, one record per signal cycle.

SimulatedIntersection feeds it from demo_source, CameraIntersection from a camera
or video file. Both keep `snapshot`, `history` and `forecast()` up to date for the
API to read.
"""

import threading
import time
from collections import deque
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from backend import predictor
from backend.ai_engine import TrafficAIEngine
from backend.decision_engine import (
    GREEN_PHASES,
    SignalController,
    SignalPhase,
    TrafficDecisionEngine,
    phase_serving,
)
from backend.demo_source import WIDTH, JunctionSimulation
from backend.detector import VehicleDetector
from backend.multi_camera_manager import MultiCameraManager
from backend.traffic_analyzer import TrafficAnalyzer, congestion_level

HISTORY_CYCLES = 40
SWITCH_ACTIONS = ("switch_phase", "immediate_green")


class Intersection:
    source = ""

    def __init__(self, camera_id: str, lanes: Dict[str, Dict], frame_width: int,
                 detector: Optional[VehicleDetector] = None,
                 on_event: Optional[Callable[[Dict], None]] = None):
        self.camera_id = camera_id
        self.engine = TrafficAIEngine(camera_id, TrafficAnalyzer(lanes), frame_width, detector)
        self.decisions = TrafficDecisionEngine([camera_id])
        self.signal = SignalController()
        self.on_event = on_event
        self.history: deque = deque(maxlen=HISTORY_CYCLES)  # newest first
        self.snapshot: Dict = {}
        self.error: Optional[str] = None
        self.lock = threading.RLock()
        self._counts = {lane: 0 for lane in lanes}      # latest look
        self._at_green: Dict[str, int] = {}             # vehicles there when the light turned green
        self._greens: Dict[SignalPhase, float] = {}
        self._cycle_started: Optional[float] = None
        self._cycle_emergency: Optional[str] = None
        self._seen_emergencies: set = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def _run(self):
        raise NotImplementedError

    def jpeg(self) -> Optional[bytes]:
        """Current picture with the detected vehicles, or None if there is none yet."""
        raise NotImplementedError

    # ------------------------------------------------------------
    # Signal decisions
    # ------------------------------------------------------------
    def observe(self, results: Dict, ts: float):
        """Take one look at the traffic and decide what the lights should do."""
        counts = self._counts = results["metrics"]["lane_counts"]
        decision = self.decisions.process_intersection(self.camera_id, {
            "lane_counts": counts,
            "priority_vehicles": results["priority_vehicles"],
            "current_phase": self.signal.phase,
            "phase_elapsed_time": self.signal.elapsed,
        })
        self._note_emergencies(results["priority_vehicles"], ts)
        if decision["action"] in SWITCH_ACTIONS:
            self._greens[self.signal.phase] = round(self.signal.elapsed, 1)
            self.signal.switch()
        self._publish(results, decision, ts)

    def advance_signal(self, dt: float, ts: float):
        if not self.signal.tick(dt):
            return
        if self.signal.phase == SignalPhase.NORTH_SOUTH_GREEN:
            self._finish_cycle(ts)
        for lane, vehicles in self._counts.items():
            if phase_serving(lane) == self.signal.phase:
                self._at_green[lane] = vehicles

    def _finish_cycle(self, ts: float):
        """Both roads have had their green: store the cycle and start the next one."""
        expected = self.forecast()["predicted_counts"]
        if self._cycle_started is not None:  # the first cycle was only partly seen
            record = {
                "timestamp": round(ts * 1000),
                "cycle_seconds": round(ts - self._cycle_started, 1),
                "vision": {"lane_counts": dict(self._at_green)},
                "prediction": {"predicted_counts": expected},
                "optimize": {"green_times": {
                    lane: self._greens.get(phase_serving(lane), 0.0) for lane in self._at_green
                }},
                "emergency": self._cycle_emergency,
            }
            self.history.appendleft(record)
            self._emit({"type": "cycle", "ts": ts, **record})
        self._cycle_started = ts
        self._cycle_emergency = None
        self._at_green = {}
        self._greens = {}

    def _note_emergencies(self, vehicles: List[Dict], ts: float):
        for vehicle in vehicles:
            if vehicle["lane"] is None:
                continue
            self._cycle_emergency = vehicle["lane"]
            if vehicle["id"] not in self._seen_emergencies:
                self._seen_emergencies.add(vehicle["id"])
                self._emit({"type": "emergency", "ts": ts, "vehicle": vehicle["class"],
                            "lane": vehicle["lane"]})

    def _emit(self, event: Dict):
        if self.on_event:
            self.on_event({"camera_id": self.camera_id, **event})

    # ------------------------------------------------------------
    # What the API reads
    # ------------------------------------------------------------
    def forecast(self) -> Dict:
        """Vehicles expected per approach in the next cycle, and the greens they would get."""
        past = [cycle["vision"]["lane_counts"] for cycle in reversed(self.history)]
        expected = predictor.forecast(past)
        return {
            "predicted_congestion": predictor.congestion(expected),
            "predicted_counts": expected,
            "green_times": self.decisions.plan_green_times(expected),
        }

    def _publish(self, results: Dict, decision: Dict, ts: float):
        metrics = results["metrics"]
        lane_counts = metrics["lane_counts"]
        in_green = self.signal.phase in GREEN_PHASES
        planned_green = decision["signal_timing"]["green_time"] if in_green else None
        # A road that is green now keeps the time it was given when it turned green.
        plan = {
            lane: planned_green if in_green and phase_serving(lane) == self.signal.phase else seconds
            for lane, seconds in decision["green_times"].items()
        }
        self.snapshot = {
            "camera_id": self.camera_id,
            "source": self.source,
            "timestamp": round(ts * 1000),
            "vision": {
                "lane_counts": lane_counts,
                "congestion": {lane: congestion_level(n) for lane, n in lane_counts.items()},
                "queue_lengths": metrics["queue_lengths"],
                "vehicle_classes": metrics["vehicle_classes"],
                "average_wait": metrics["wait_times"]["average_wait"],
                "total": results["active_tracks"],
            },
            "plan": {"green_times": plan},
            "signal": {
                "phase": self.signal.phase.value,
                "lights": self.signal.lights(),
                "elapsed": round(self.signal.elapsed, 1),
                "planned_green": planned_green,
            },
            "decision": {k: decision[k] for k in ("action", "reason", "priority_lane") if k in decision},
            "emergency": next((v["lane"] for v in results["priority_vehicles"] if v["lane"]), None),
        }


class SimulatedIntersection(Intersection):
    source = "simulation"
    TICK = 0.1            # seconds per simulation step
    LOOK_EVERY = 5        # steps between two looks at the traffic
    WARM_UP = 20 * 60     # seconds simulated before the server starts

    def __init__(self, camera_id: str = "demo", seed=None, on_event=None):
        self.simulation = JunctionSimulation(seed)
        super().__init__(camera_id, self.simulation.lane_polygons(), WIDTH)
        self._steps = 0
        self._picture = (0.0, None)
        self._warm_up()
        self.on_event = on_event  # set after the warm-up, which should not fill the log

    def _warm_up(self):
        """Run ahead so the dashboard opens with past cycles instead of empty charts."""
        now, steps = time.time(), round(self.WARM_UP / self.TICK)
        for i in range(steps):
            self.advance(now - (steps - i) * self.TICK)

    def advance(self, ts: float):
        self.simulation.step(self.TICK, self.signal.lights())
        self._steps += 1
        if self._steps % self.LOOK_EVERY == 0:
            self.observe(self.engine.process_tracks(self.simulation.tracks(), ts), ts)
        self.advance_signal(self.TICK, ts)

    def _run(self):
        next_step = time.monotonic()
        while not self._stop.is_set():
            with self.lock:
                self.advance(time.time())
            next_step = max(next_step + self.TICK, time.monotonic() - 1)
            self._stop.wait(max(0.0, next_step - time.monotonic()))

    def jpeg(self) -> bytes:
        with self.lock:
            drawn_at, picture = self._picture
            if picture is None or drawn_at != self.simulation.time:
                picture = encode_jpeg(self.simulation.render(self.signal.lights()))
                self._picture = (self.simulation.time, picture)
            return picture


class CameraIntersection(Intersection):
    source = "camera"

    def __init__(self, camera_id: str, cameras: MultiCameraManager, detector: VehicleDetector,
                 lanes: Dict[str, Dict], frame_width: int, on_event=None):
        super().__init__(camera_id, lanes, frame_width, detector, on_event)
        self.cameras = cameras
        self._tracks: List[Dict] = []

    def _run(self):
        last = time.time()
        while not self._stop.is_set():
            frame = self.cameras.get_frame(self.camera_id)
            if frame is None:
                if not self.cameras.is_running(self.camera_id):
                    self.error = "The camera stopped sending pictures."
                    return
                self._stop.wait(0.05)
                continue
            try:
                ts = time.time()
                results = self.engine.process_frame(frame, ts)
                with self.lock:
                    self._tracks = results["tracks"]
                    self.observe(results, ts)
                    self.advance_signal(ts - last, ts)
                last = ts
            except Exception as exc:  # shown on the dashboard instead of a frozen picture
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"[Intersection] {self.camera_id}: {self.error}")
                return
            self._stop.wait(0.01)

    def jpeg(self) -> Optional[bytes]:
        frame = self.cameras.get_frame(self.camera_id)
        if frame is None:
            return None
        return encode_jpeg(draw_tracks(frame, self._tracks))


# ----------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------
def draw_tracks(frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
    picture = frame.copy()
    thickness = max(2, round(picture.shape[1] / 640))
    for track in tracks:
        x1, y1, x2, y2 = map(int, track["bbox"])
        cv2.rectangle(picture, (x1, y1), (x2, y2), (110, 200, 60), thickness)
        cv2.putText(picture, track["class_name"], (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3 * thickness, (110, 200, 60), thickness - 1, cv2.LINE_AA)
    return picture


def encode_jpeg(frame: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode the picture")
    return data.tobytes()
