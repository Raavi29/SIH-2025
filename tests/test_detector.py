import cv2
import pytest

pytest.importorskip("torch")

from backend.detector import DEFAULT_WEIGHTS, VehicleDetector  # noqa: E402

ROOT = DEFAULT_WEIGHTS.parents[3]


def test_trained_model_finds_the_vehicles_in_a_validation_picture():
    """One street scene cut from the validation sheet: a bus and two cars up close."""
    sheet = cv2.imread(str(ROOT / "results/exp5/val_batch0_labels.jpg"))
    scene = cv2.resize(sheet[560:815, 12:468], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    found = [d["class_name"] for d in VehicleDetector().detect(scene)]
    assert "bus" in found
    assert found.count("car") >= 2
