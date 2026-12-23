# backend/risk_evaluator.py

import math
from typing import Dict, List


class RiskEvaluator:
    """
    Unified evaluator that combines all heuristic detectors into:
    - risk_score: float (0 to 1)
    - risk_type: string summary
    - recommended_action: extend_green / alert / emergency_stop
    """

    def __init__(self):
        # Weight contributions (tunable later)
        self.weights = {
            "gap_insertion": 0.35,
            "side_cutting": 0.30,
            "wrong_way": 0.25,
            "red_light_jump": 0.20,
            "speeding": 0.15,
        }

    def evaluate(self, detections: List[Dict]) -> Dict:
        """
        Each detection must include flags:
        {
            "id": int,
            "bbox": [...],
            "speed_kmh": float,
            "gap_insertion": bool,
            "side_cutting": bool,
            "wrong_way": bool,
            "red_light_jump": bool
        }
        """

        if not detections:
            return {
                "risk_score": 0.0,
                "risk_type": "none",
                "recommended_action": "normal"
            }

        risk_values = []
        risk_events = []

        for obj in detections:
            obj_score = 0

            if obj.get("gap_insertion"):
                obj_score += self.weights["gap_insertion"]
                risk_events.append("gap_insertion")

            if obj.get("side_cutting"):
                obj_score += self.weights["side_cutting"]
                risk_events.append("side_cutting")

            if obj.get("wrong_way"):
                obj_score += self.weights["wrong_way"]
                risk_events.append("wrong_way")

            if obj.get("red_light_jump"):
                obj_score += self.weights["red_light_jump"]
                risk_events.append("red_light_jump")

            # Speeding heuristic
            if obj.get("speed_kmh", 0) > 55:  # adjustable threshold
                obj_score += self.weights["speeding"]
                risk_events.append("speeding")

            if obj_score > 0:
                risk_values.append(obj_score)

        if not risk_values:
            return {
                "risk_score": 0.0,
                "risk_type": "none",
                "recommended_action": "normal"
            }

        final_score = min(1.0, sum(risk_values))

        # action recommendations
        if final_score >= 0.75:
            action = "emergency_stop"
        elif final_score >= 0.40:
            action = "alert_driver"
        else:
            action = "extend_green"

        return {
            "risk_score": final_score,
            "risk_type": " + ".join(sorted(set(risk_events))),
            "recommended_action": action
        }
