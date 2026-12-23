import base64
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import server

LANES = {"north", "south", "east", "west"}


class FakeDetector:
    """Stands in for the model: reports one car in the north lane."""

    def detect(self, frame):
        height, width = frame.shape[:2]
        x, y = width * 0.53, height * 0.2
        return [{"bbox": [x - 10, y - 10, x + 10, y + 10], "class_name": "car", "confidence": 0.9}]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    server.EVENTS_DB = str(tmp_path_factory.mktemp("data") / "events.db")
    with TestClient(server.APP) as client:
        yield client


@pytest.fixture
def fake_detector(monkeypatch):
    monkeypatch.setattr(server, "_get_detector", FakeDetector)


def png(width=320, height=240):
    return cv2.imencode(".png", np.full((height, width, 3), 90, np.uint8))[1].tobytes()


def test_dashboard_calls_are_answered_with_what_it_reads(client):
    live = client.get("/live_data").json()
    assert set(live["vision"]["lane_counts"]) == LANES
    assert set(live["prediction"]["predicted_congestion"].values()) <= {"low", "medium", "high"}
    assert set(live["plan"]["green_times"]) == LANES
    assert set(live["signal"]["lights"].values()) <= {"red", "yellow", "green"}
    assert live["cycle_log"][0]["optimize"]["green_times"]

    history = client.get("/history").json()["history"]
    assert history[0]["timestamp"] > history[-1]["timestamp"]
    assert set(client.get("/predict").json()["green_times"]) == LANES
    assert client.get("/get_signal_plan").json()["plan"]["green_times"]


def test_the_simulation_moves_on(client):
    before = client.get("/live_data").json()["timestamp"]
    time.sleep(1.2)
    assert client.get("/live_data").json()["timestamp"] > before


def test_status_lists_the_demo(client):
    assert client.get("/status").json()["cameras"] == [
        {"id": "demo", "source": "simulation", "running": True, "error": None}
    ]


def test_unknown_camera_is_404(client):
    response = client.get("/live_data", params={"camera_id": "nope"})
    assert response.status_code == 404
    assert "nope" in response.json()["error"]


def test_video_socket_sends_jpegs(client):
    with client.websocket_connect("/ws/video/demo") as socket:
        assert socket.receive_bytes()[:2] == b"\xff\xd8"


def test_uploaded_picture_is_counted_by_lane(client, fake_detector):
    frame = "data:image/png;base64," + base64.b64encode(png()).decode()
    out = client.post("/upload_frame", json={"frame": frame}).json()
    assert out["vision"]["total"] == 1
    assert out["vision"]["lane_counts"]["north"] == 1
    assert out["image"].startswith("data:image/jpeg;base64,")
    assert client.get("/events/recent").json()["events"][0]["type"] == "analyze_frame"


def test_analyze_accepts_a_file(client, fake_detector):
    response = client.post("/analyze", files={"file": ("a.png", png(), "image/png")})
    assert response.json()["vision"]["vehicle_classes"] == {"car": 1}


@pytest.mark.parametrize("frame", ["data:image/png;base64,@@@", base64.b64encode(b"hello").decode(), ""])
def test_unreadable_pictures_are_refused(client, fake_detector, frame):
    assert client.post("/upload_frame", json={"frame": frame}).status_code == 400


def test_video_file_runs_as_a_camera(client, fake_detector, tmp_path):
    path = str(tmp_path / "road.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(20):
        writer.write(np.full((240, 320, 3), 90, np.uint8))
    writer.release()

    form = {"camera_id": "road", "source": path}
    assert client.post("/start_stream", data=form).status_code == 200
    assert client.post("/start_stream", data=form).status_code == 409
    deadline = time.time() + 5
    live = {}
    while time.time() < deadline and not live.get("vision"):
        live = client.get("/live_data", params={"camera_id": "road"}).json()
        time.sleep(0.05)
    assert live["source"] == "camera"
    assert live["vision"]["lane_counts"]["north"] == 1
    assert client.post("/stop_stream", data={"camera_id": "road"}).status_code == 200
    assert client.get("/live_data", params={"camera_id": "road"}).status_code == 404


def test_missing_camera_is_reported(client, fake_detector):
    response = client.post("/start_stream", data={"camera_id": "x", "source": "/no/such/file.mp4"})
    assert response.status_code == 400


def test_other_websites_can_not_control_the_backend(client):
    response = client.post("/stop_stream", data={"camera_id": "demo"},
                           headers={"Origin": "https://example.com"})
    assert response.status_code == 403
    assert client.get("/status").json()["cameras"][0]["running"]
