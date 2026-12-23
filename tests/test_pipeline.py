import cv2
import numpy as np
import pytest

from backend.ai_engine import DeepSortTracker, TrafficAIEngine
from backend.demo_source import HEIGHT, WIDTH, JunctionSimulation
from backend.event_logger import EventLogger
from backend.intersection import SimulatedIntersection
from backend.predictor import congestion, forecast
from backend.traffic_analyzer import TrafficAnalyzer

LANES = {
    "north": {"poly": [[0, 0], [100, 0], [100, 100], [0, 100]]},
    "east": {"poly": [[200, 0], [300, 0], [300, 100], [200, 100]]},
}


def vehicle(id, x, speed=50.0, name="car"):
    return {"id": id, "class_name": name, "confidence": 1.0,
            "bbox": [x, 40, x + 20, 60], "speed_px_s": speed}


@pytest.fixture(scope="module")
def junction():
    """Twenty simulated minutes. Built once, only read by the tests."""
    return SimulatedIntersection("demo", seed=7)


def test_metrics_per_lane():
    engine = TrafficAIEngine("c", TrafficAnalyzer(LANES), frame_width=640)
    engine.process_tracks([vehicle(1, 10, speed=0)], ts=100)
    out = engine.process_tracks(
        [vehicle(1, 10, speed=0), vehicle(2, 60), vehicle(3, 210, name="ambulance"), vehicle(4, 400)],
        ts=104,
    )
    metrics = out["metrics"]
    assert metrics["lane_counts"] == {"north": 2, "east": 1}
    assert metrics["queue_lengths"] == {"north": 1, "east": 0}
    assert metrics["wait_times"]["north"] == 4
    assert metrics["unassigned"] == 1
    assert out["priority_vehicles"] == [{"id": 3, "class": "ambulance", "lane": "east"}]


def test_tracker_keeps_the_id_of_a_moving_vehicle_and_drops_it_after_max_age():
    tracker = DeepSortTracker(max_age=3)
    for i in range(5):
        tracker.predict(0.1)
        tracker.update([{"bbox": [i * 4, 0, i * 4 + 40, 40], "class_name": "car", "confidence": 1}], i)
    assert [t.id for t in tracker.get_active_tracks()] == [1]
    for i in range(3):
        tracker.predict(0.1)
        tracker.update([], 5 + i)
    assert len(tracker.tracks) == 1
    tracker.predict(0.1)
    tracker.update([], 8)
    assert tracker.tracks == []


def test_forecast_follows_the_newest_cycles():
    assert forecast([]) == {}
    assert forecast([{"north": 4}]) == {"north": 4}
    assert 8 < forecast([{"north": 0}, {"north": 10}, {"north": 10}])["north"] < 10
    assert congestion({"a": 1, "b": 6, "c": 12}) == {"a": "low", "b": "medium", "c": "high"}


def test_vehicles_never_overlap_or_run_a_red_light():
    sim = JunctionSimulation(seed=1)
    red = {name: "red" for name in sim.approaches}
    for _ in range(1200):
        sim.step(0.1, red)
        for approach in sim.approaches.values():
            for lane in approach.lanes:
                for ahead, behind in zip(lane, lane[1:]):
                    assert behind.front <= ahead.front - ahead.length
                assert all(v.front <= approach.stop_line + 1 for v in lane)
    assert sim.passed == 0


def test_every_simulated_vehicle_before_the_stop_line_is_in_the_right_lane():
    sim = JunctionSimulation(seed=2)
    for _ in range(600):
        sim.step(0.1, {name: "red" for name in sim.approaches})
    engine = TrafficAIEngine("c", TrafficAnalyzer(sim.lane_polygons()), WIDTH)
    counts = engine.process_tracks(sim.tracks(), 0)["metrics"]["lane_counts"]
    for name, approach in sim.approaches.items():
        in_view = sum(v.front >= 4 for lane in approach.lanes for v in lane)
        assert counts[name] == in_view


def test_simulated_junction_opens_with_finished_cycles(junction):
    assert len(junction.history) >= 15
    stamps = [cycle["timestamp"] for cycle in junction.history]
    assert stamps == sorted(stamps, reverse=True)
    for cycle in junction.history:
        assert set(cycle["vision"]["lane_counts"]) == {"north", "south", "east", "west"}
        assert all(5 <= s <= 90 for s in cycle["optimize"]["green_times"].values())


def test_traffic_keeps_flowing(junction):
    waiting = sum(len(a.waiting_outside) for a in junction.simulation.approaches.values())
    assert junction.simulation.passed > 900
    assert waiting < 20


def test_ambulance_gets_a_green_light():
    junction = SimulatedIntersection("demo", seed=11)
    events = []
    junction.on_event = events.append
    while junction.signal.phase.value != "north_south_green":
        junction.advance(0.0)
    junction.simulation.send_ambulance("east")
    for step in range(600):
        junction.advance(step * 0.1)
        if junction.signal.lights()["east"] == "green":
            break
    assert step * 0.1 < 20
    assert any(e["type"] == "emergency" and e["lane"] == "east" for e in events)


def test_picture_is_a_jpeg_of_the_junction(junction):
    picture = cv2.imdecode(np.frombuffer(junction.jpeg(), np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (HEIGHT, WIDTH, 3)


def test_event_log_returns_the_newest_first_and_stays_small():
    log = EventLogger(":memory:", max_events=3)
    for i in range(5):
        log.log({"type": "cycle", "n": i})
    assert [e["n"] for e in log.query_recent(10)] == [4, 3, 2]
