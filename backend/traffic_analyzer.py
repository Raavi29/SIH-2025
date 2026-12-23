# backend/traffic_analyzer.py
import numpy as np
import cv2
from typing import Dict, Any

EMERGENCY_WORDS = ("ambulance", "fire", "police", "rescue", "emergency")


def congestion_level(vehicles: float) -> str:
    """low / medium / high for one approach."""
    if vehicles < 4:
        return "low"
    if vehicles < 10:
        return "medium"
    return "high"


class TrafficAnalyzer:
    def __init__(self, lanes: Dict[str, Any] = None):
        self.lanes = {}
        lanes = lanes or {}
        for k, v in lanes.items():
            poly = v.get("poly", []) if isinstance(v, dict) else []
            try:
                polygon = np.array(poly, dtype=np.int32)
            except Exception:
                polygon = np.array([], dtype=np.int32)
            self.lanes[str(k)] = {"poly": poly, "polygon": polygon}

    def _point_in_poly(self, pt, polygon):
        if polygon is None or polygon.size == 0:
            return False
        try:
            return cv2.pointPolygonTest(polygon, (int(pt[0]), int(pt[1])), False) >= 0
        except Exception:
            return False

    def analyze(self, detections):
        stats = {lid: {"vehicle_count":0,"vehicles":[],"congestion_level":"low","emergency_present":False,"lane_cutting_detected":False} for lid in self.lanes.keys()}
        for d in (detections or []):
            if not isinstance(d, dict):
                continue
            bbox = d.get("bbox",[0,0,0,0])
            cx = (bbox[0]+bbox[2])/2.0
            cy = (bbox[1]+bbox[3])/2.0
            for lid, info in self.lanes.items():
                if self._point_in_poly((cx,cy), info["polygon"]):
                    stats[lid]["vehicles"].append(d)
                    stats[lid]["vehicle_count"] += 1
                    cname = str(d.get("class_name","")).lower()
                    if any(w in cname for w in EMERGENCY_WORDS):
                        stats[lid]["emergency_present"] = True
        for lid, info in stats.items():
            info["congestion_level"] = congestion_level(info["vehicle_count"])
        return {"lane_stats": stats}
