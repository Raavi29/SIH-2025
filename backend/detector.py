# backend/detector.py
"""Finds vehicles in a camera frame with the model trained on the Indian Driving Dataset."""

import os
import threading
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "results/exp5/weights/best.pt"

# The model also knows people, animals and signs. Only these count as traffic.
# "rider" is left out because the motorcycle under the rider is already counted.
VEHICLE_CLASSES = {
    "car", "bus", "autorickshaw", "vehicle fallback", "truck",
    "motorcycle", "bicycle", "trailer", "caravan",
}


class DetectorUnavailable(RuntimeError):
    """Camera frames can't be read because PyTorch or the weights are missing."""


class VehicleDetector:
    def __init__(self, weights=None, image_size: int = 640,
                 confidence: float = 0.35, overlap: float = 0.45):
        weights = Path(weights or os.environ.get("GREENLIGHT_WEIGHTS") or DEFAULT_WEIGHTS)
        try:
            import torch
            from backend.yolov5_weights import load_yolov5
        except ImportError as exc:
            raise DetectorUnavailable(
                "Reading camera frames needs PyTorch: pip install -r requirements-vision.txt"
            ) from exc
        if not weights.exists():
            raise DetectorUnavailable(f"Model weights not found: {weights}")

        self._torch = torch
        self._lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.names = load_yolov5(weights)
        self.model.to(self.device)
        self.image_size = image_size
        self.confidence = confidence
        self.overlap = overlap

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Vehicles in a BGR frame: [{"bbox": [x1, y1, x2, y2], "class_name", "confidence"}]."""
        torch = self._torch
        image, scale, (left, top) = self._letterbox(frame)
        tensor = torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float() / 255
        with self._lock, torch.inference_mode():
            rows = self.model(tensor)[0].cpu().numpy()

        class_ids = rows[:, 5:].argmax(1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + class_ids]
        keep = scores >= self.confidence
        rows, class_ids, scores = rows[keep], class_ids[keep], scores[keep]
        if len(rows) == 0:
            return []

        width_height = rows[:, 2:4]
        corners = rows[:, 0:2] - width_height / 2
        # Overlapping boxes of one class are the same vehicle, so keep the best one.
        kept = cv2.dnn.NMSBoxesBatched(
            np.hstack([corners, width_height]).tolist(), scores.tolist(),
            class_ids.tolist(), self.confidence, self.overlap,
        )

        height, width = frame.shape[:2]
        found = []
        for i in np.array(kept).flatten():
            name = self.names[int(class_ids[i])]
            if name not in VEHICLE_CLASSES:
                continue
            x1, y1 = (corners[i] - (left, top)) / scale
            x2, y2 = (corners[i] + width_height[i] - (left, top)) / scale
            found.append({
                "bbox": [
                    float(max(0, x1)), float(max(0, y1)),
                    float(min(width, x2)), float(min(height, y2)),
                ],
                "class_name": name,
                "confidence": float(scores[i]),
            })
        return found

    def _letterbox(self, frame):
        """Resize to the model's square input, padding the short side with grey."""
        height, width = frame.shape[:2]
        scale = self.image_size / max(height, width)
        new_w, new_h = round(width * scale), round(height * scale)
        left, top = (self.image_size - new_w) // 2, (self.image_size - new_h) // 2
        canvas = np.full((self.image_size, self.image_size, 3), 114, np.uint8)
        resized = cv2.resize(frame, (new_w, new_h))
        canvas[top:top + new_h, left:left + new_w] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return canvas, scale, (left, top)
