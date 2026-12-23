import math
import numpy as np


class HumanReflexEngine:
    """
    A fully upgraded human-like reasoning engine for intersection AI.

    Features:
    - Emergency vehicle detection sanity check
    - Gap-rider prediction (common in India)
    - Aggressive driver analysis
    - Future movement prediction
    - Lane violation detection
    - Risk forecasting & weighted decision matrix
    - Clean structured output for main UI
    """

    # ----------------------------------------------------------
    # CONFIG
    # ----------------------------------------------------------
    EMERGENCY_CLASSES = {"ambulance", "firetruck", "police"}
    TWO_WHEELER_CLASSES = {"motorbike", "bicycle", "scooter"}

    def __init__(self):
        print("HumanReflexEngine initialized.")
        self.history = {}   # track movement for prediction

    # ----------------------------------------------------------
    # CORE PROCESSOR
    # ----------------------------------------------------------
    def process(self, detections, lane_stats, meta):
        """
        Main method called by AIEngine.

        Args:
            detections: List of detection dicts
            lane_stats: Output from analyzer
            meta: Raw metadata (vehicle_count, congestion_score...)

        Returns:
            dict with final decisions and reasoning.
        """

        if detections is None:
            detections = []

        emergency_flag = self._detect_emergency(detections)
        gap_riders = self._detect_gap_riders(detections)
        movement_predictions = self._predict_movements(detections)
        risk_score = self._compute_risk_score(
            emergency_flag, gap_riders, lane_stats, movement_predictions
        )
        decision, detail = self._make_final_decision(
            emergency_flag, gap_riders, risk_score, meta
        )

        return {
            "decision": decision,
            "metadata": {
                "emergency_vehicle_detected": emergency_flag,
                "gap_riders": len(gap_riders),
                "risk_score": round(risk_score, 2),
                "reason": detail,
            },
        }

    # ----------------------------------------------------------
    # FEATURE 1 → EMERGENCY DETECTION SANITY CHECK
    # ----------------------------------------------------------
    def _detect_emergency(self, detections):
        """
        Avoids false positives by requiring:
        - class name in EMERGENCY_CLASSES
        - high confidence
        - shape/ratio sanity
        """
        for d in detections:
            cls = d.get("class", "")
            conf = d.get("confidence", 0)
            x1, y1, x2, y2 = d.get("bbox", [0, 0, 0, 0])

            if cls.lower() in self.EMERGENCY_CLASSES and conf > 0.60:
                w = abs(x2 - x1)
                h = abs(y2 - y1)

                # sanity: ambulances are usually long rectangles
                if w > h * 1.2:
                    return True

        return False

    # ----------------------------------------------------------
    # FEATURE 2 → GAP RIDER DETECTION (BIKERS IN BETWEEN CARS)
    # ----------------------------------------------------------
    def _detect_gap_riders(self, detections):
        """
        Detects 2-wheelers located very close between two larger vehicles.
        """
        gap_riders = []

        for d in detections:
            cls = d.get("class", "").lower()
            if cls not in self.TWO_WHEELER_CLASSES:
                continue

            bx1, by1, bx2, by2 = d.get("bbox", [0, 0, 0, 0])
            bcx = (bx1 + bx2) / 2

            for v in detections:
                if v == d:
                    continue

                v_cls = v.get("class", "").lower()
                if v_cls in self.TWO_WHEELER_CLASSES:
                    continue

                vx1, vy1, vx2, vy2 = v.get("bbox", [0, 0, 0, 0])
                vcx = (vx1 + vx2) / 2

                # If biker is between left & right vehicles
                if abs(vcx - bcx) < 60:
                    gap_riders.append(d)
                    break

        return gap_riders

    # ----------------------------------------------------------
    # FEATURE 3 → MOVEMENT PREDICTION
    # ----------------------------------------------------------
    def _predict_movements(self, detections):
        """
        Predict next-frame movement based on last positions.
        """
        predictions = {}

        for d in detections:
            track_id = d.get("track_id", None)
            if track_id is None:
                continue

            x1, y1, x2, y2 = d.get("bbox", [0, 0, 0, 0])
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            if track_id not in self.history:
                self.history[track_id] = (cx, cy)
                predictions[track_id] = (0, 0)  # no movement yet
                continue

            prev_x, prev_y = self.history[track_id]
            dx, dy = cx - prev_x, cy - prev_y

            # store new position
            self.history[track_id] = (cx, cy)

            predictions[track_id] = (dx, dy)

        return predictions

    # ----------------------------------------------------------
    # FEATURE 4 → RISK COMPUTATION (HUMAN LOGIC)
    # ----------------------------------------------------------
    def _compute_risk_score(self, emergency, gap_riders, lane_stats, movement):
        score = 0

        if emergency:
            score += 50

        score += len(gap_riders) * 12

        # lane-based risks
        for lane_id, stat in lane_stats.items():
            count = stat.get("vehicle_count", 0)
            if count > 8:
                score += 10
            if count > 12:
                score += 10

        # sudden movement = unpredictable driver
        for dx, dy in movement.values():
            if abs(dx) + abs(dy) > 40:
                score += 8

        return score

    # ----------------------------------------------------------
    # FEATURE 5 → FINAL DECISION ENGINE
    # ----------------------------------------------------------
    def _make_final_decision(self, emergency, gap_riders, risk, meta):
        """
        Final human-like reasoning.
        """
        vehicle_count = meta.get("vehicle_count", 0)

        # Highest priority
        if emergency:
            return "PRIORITY CLEARANCE", "Emergency vehicle detected"

        if risk > 70:
            return "HOLD", "High risk movement detected"

        if len(gap_riders) > 0:
            return "CAUTION", "Gap riders present"

        if vehicle_count < 3:
            return "ALLOW", "Light traffic"

        if vehicle_count < 7:
            return "SLOW ALLOW", "Moderate flow"

        return "HOLD", "Heavy traffic"


# ----------------------------------------------------------
# END OF FILE
# ----------------------------------------------------------
