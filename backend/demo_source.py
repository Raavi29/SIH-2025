# backend/demo_source.py
"""
A simulated four-way junction, so the whole system runs without a camera.

Vehicles arrive at random, follow the one in front and stop at red lights. The
simulation stands in for the camera and the detector only: lane counts, forecasts
and signal decisions come from the same code that handles real frames.

Traffic keeps left, as in India. Positions are pixels in a 960 x 720 top view.
"""

import math
import random
from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List

import cv2
import numpy as np

WIDTH, HEIGHT = 960, 720
CENTRE = (WIDTH // 2, HEIGHT // 2)
LANE = 32                 # width of one traffic lane
ROAD_HALF = 2 * LANE + 3  # two lanes each way and a centre line
STOP_GAP = 14             # stop line to the edge of the junction

# Direction of travel. North is up, so traffic from the north drives down.
HEADING = {"north": (0, 1), "south": (0, -1), "west": (1, 0), "east": (-1, 0)}

# name: length, width, top speed (px/s), share of traffic, colours (BGR)
VEHICLES = {
    "motorcycle":   (18, 8, 95, 0.36, [(60, 60, 200), (70, 70, 70), (170, 90, 40)]),
    "car":          (32, 16, 90, 0.32, [(235, 235, 235), (60, 60, 190), (150, 110, 60), (90, 90, 90)]),
    "autorickshaw": (23, 14, 70, 0.18, [(40, 200, 245)]),
    "bus":          (62, 20, 70, 0.05, [(190, 110, 40)]),
    "truck":        (52, 19, 65, 0.05, [(70, 130, 200)]),
    "bicycle":      (16, 6, 45, 0.04, [(120, 170, 90)]),
    "ambulance":    (38, 17, 115, 0.0, [(250, 250, 250)]),
}

ACCELERATION, BRAKING, HEADWAY, MIN_GAP = 24.0, 32.0, 1.1, 7.0


@dataclass
class Approach:
    """One arm of the junction. Traffic volume rises and falls around `per_second`."""

    name: str
    per_second: float
    swing_phase: float
    lanes: List[List["Vehicle"]] = field(default_factory=lambda: [[], []])
    waiting_outside: List["Vehicle"] = field(default_factory=list)

    @property
    def half_length(self) -> int:
        return CENTRE[1] if self.name in ("north", "south") else CENTRE[0]

    @property
    def stop_line(self) -> float:
        return self.half_length - ROAD_HALF - STOP_GAP


@dataclass
class Vehicle:
    id: int
    kind: str
    lane: int
    colour: tuple
    top_speed: float
    front: float = 0.0  # distance of the front bumper from the edge of the view
    speed: float = 0.0

    @property
    def length(self) -> int:
        return VEHICLES[self.kind][0]

    @property
    def width(self) -> int:
        return VEHICLES[self.kind][1]


class JunctionSimulation:
    def __init__(self, seed=None, ambulance_every: float = 400.0):
        self.random = random.Random(seed)
        self.ambulance_every = ambulance_every
        self.time = 0.0
        self.passed = 0
        self._ids = count(1)
        self.approaches = {
            "north": Approach("north", 0.24, 0.0),
            "south": Approach("south", 0.20, 1.2),
            "east": Approach("east", 0.32, 3.0),
            "west": Approach("west", 0.28, 4.1),
        }
        self._background = _draw_background()

    # ------------------------------------------------------------
    # Traffic
    # ------------------------------------------------------------
    def step(self, dt: float, lights: Dict[str, str]):
        self.time += dt
        for approach in self.approaches.values():
            self._arrivals(approach, dt)
            for lane in approach.lanes:
                self._drive(approach, lane, lights[approach.name], dt)
        if self.random.random() < dt / self.ambulance_every:
            self.send_ambulance(self.random.choice(list(self.approaches)))

    def send_ambulance(self, approach_name: str):
        self.approaches[approach_name].waiting_outside.insert(0, self._new_vehicle("ambulance"))

    def _arrivals(self, approach: Approach, dt: float):
        swing = 1 + 0.65 * math.sin(2 * math.pi * self.time / 600 + approach.swing_phase)
        if self.random.random() < approach.per_second * swing * dt:
            kinds = [k for k in VEHICLES if VEHICLES[k][3] > 0]
            shares = [VEHICLES[k][3] for k in kinds]
            kind = self.random.choices(kinds, shares)[0]
            approach.waiting_outside.append(self._new_vehicle(kind))

        if approach.waiting_outside:
            def free_space(lane):
                return lane[-1].front - lane[-1].length if lane else math.inf
            lane_index = max((0, 1), key=lambda i: free_space(approach.lanes[i]))
            lane = approach.lanes[lane_index]
            if free_space(lane) > MIN_GAP:
                vehicle = approach.waiting_outside.pop(0)
                vehicle.lane = lane_index
                vehicle.speed = min(vehicle.top_speed, lane[-1].speed if lane else math.inf)
                lane.append(vehicle)

    def _new_vehicle(self, kind: str) -> Vehicle:
        _, _, top_speed, _, colours = VEHICLES[kind]
        return Vehicle(
            id=next(self._ids), kind=kind, lane=0, colour=self.random.choice(colours),
            top_speed=top_speed * self.random.uniform(0.9, 1.1),
        )

    def _drive(self, approach: Approach, lane: List[Vehicle], light: str, dt: float):
        """Intelligent Driver Model: speed up when free, slow down for what's ahead."""
        ahead = None
        for vehicle in lane:
            gap, closing = math.inf, 0.0
            if ahead is not None:
                gap = ahead.front - ahead.length - vehicle.front
                closing = vehicle.speed - ahead.speed
            to_line = approach.stop_line - vehicle.front
            if light != "green" and to_line > -2:
                can_stop = to_line >= vehicle.speed ** 2 / (2 * 2 * BRAKING)
                if can_stop and to_line + MIN_GAP < gap:
                    gap, closing = to_line + MIN_GAP, vehicle.speed

            pull = 1 - (vehicle.speed / vehicle.top_speed) ** 4
            if gap < math.inf:
                wanted = MIN_GAP + max(0.0, vehicle.speed * HEADWAY + vehicle.speed * closing
                                       / (2 * math.sqrt(ACCELERATION * BRAKING)))
                pull -= (wanted / max(gap, 0.5)) ** 2
            vehicle.speed = max(0.0, vehicle.speed + max(-3 * BRAKING, ACCELERATION * pull) * dt)
            vehicle.front += min(vehicle.speed * dt, max(0.0, gap - 1))
            ahead = vehicle

        if lane and lane[0].front - lane[0].length > 2 * approach.half_length:
            lane.pop(0)
            self.passed += 1

    # ------------------------------------------------------------
    # What a detector would report
    # ------------------------------------------------------------
    @staticmethod
    def lane_polygons() -> Dict[str, Dict]:
        """Inbound half of each road, from the edge of the view to the stop line."""
        cx, cy = CENTRE
        near = ROAD_HALF + STOP_GAP
        boxes = {
            "north": (cx, 0, cx + ROAD_HALF, cy - near),
            "south": (cx - ROAD_HALF, cy + near, cx, HEIGHT),
            "west": (0, cy - ROAD_HALF, cx - near, cy),
            "east": (cx + near, cy, WIDTH, cy + ROAD_HALF),
        }
        return {
            name: {"poly": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}
            for name, (x1, y1, x2, y2) in boxes.items()
        }

    def tracks(self) -> List[Dict]:
        found = []
        for approach, vehicle in self._vehicles():
            x1, y1, x2, y2 = _box(approach, vehicle)
            x1, x2 = max(0, x1), min(WIDTH, x2)
            y1, y2 = max(0, y1), min(HEIGHT, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue  # still outside the picture
            found.append({
                "id": vehicle.id,
                "class_name": vehicle.kind,
                "confidence": 1.0,
                "bbox": [x1, y1, x2, y2],
                "speed_px_s": round(vehicle.speed, 1),
            })
        return found

    def _vehicles(self):
        for approach in self.approaches.values():
            for lane in approach.lanes:
                for vehicle in lane:
                    yield approach, vehicle

    # ------------------------------------------------------------
    # Picture
    # ------------------------------------------------------------
    def render(self, lights: Dict[str, str]) -> np.ndarray:
        frame = self._background.copy()
        for name, colour in lights.items():
            _draw_light(frame, name, colour)
        for approach, vehicle in self._vehicles():
            _draw_vehicle(frame, approach, vehicle, blink=int(self.time * 4) % 2 == 0)
        return frame


# ----------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------
_LIGHTS = {"red": (60, 60, 230), "yellow": (40, 200, 250), "green": (110, 200, 60)}


def _point(approach_name: str, along: float, side: float):
    """Pixel for a spot `along` the approach and `side` px left of the centre line."""
    dx, dy = HEADING[approach_name]
    half = CENTRE[1] if dx == 0 else CENTRE[0]
    x = CENTRE[0] + dx * (along - half) + dy * side
    y = CENTRE[1] + dy * (along - half) - dx * side
    return x, y


def _box(approach: Approach, vehicle: Vehicle):
    middle = (vehicle.lane + 0.5) * LANE + 2
    ax, ay = _point(approach.name, vehicle.front, middle - vehicle.width / 2)
    bx, by = _point(approach.name, vehicle.front - vehicle.length, middle + vehicle.width / 2)
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def _rect(frame, approach_name, along1, along2, side1, side2, colour):
    a = _point(approach_name, along1, side1)
    b = _point(approach_name, along2, side2)
    x1, x2 = sorted((round(a[0]), round(b[0])))
    y1, y2 = sorted((round(a[1]), round(b[1])))
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)


def _draw_vehicle(frame, approach, vehicle, blink):
    middle = (vehicle.lane + 0.5) * LANE + 2
    half = vehicle.width / 2
    front, back = vehicle.front, vehicle.front - vehicle.length

    def part(from_front, to_front, side, colour):
        _rect(frame, approach.name, front - from_front, front - to_front,
              middle - side, middle + side, colour)

    dark = tuple(int(c * 0.55) for c in vehicle.colour)
    if vehicle.kind in ("motorcycle", "bicycle"):
        part(0, vehicle.length, half * 0.45, dark)
        part(vehicle.length * 0.35, vehicle.length * 0.75, half, vehicle.colour)
        return
    part(0, vehicle.length, half, vehicle.colour)
    if vehicle.kind == "autorickshaw":
        part(0, 5, half, (60, 110, 40))
    elif vehicle.kind == "truck":
        part(12, 14, half, dark)
    elif vehicle.kind == "ambulance":
        part(16, 20, half, (50, 50, 220))
        part(9, 13, half * 0.8, (230, 80, 40) if blink else (50, 50, 230))
    else:
        part(vehicle.length * 0.22, vehicle.length * 0.36, half - 2, (70, 60, 50))
        part(vehicle.length * 0.82, vehicle.length * 0.90, half - 2, (70, 60, 50))


def _draw_light(frame, approach_name, colour):
    line = (CENTRE[1] if HEADING[approach_name][0] == 0 else CENTRE[0]) - ROAD_HALF - STOP_GAP
    _rect(frame, approach_name, line + 2, line + 7, 2, ROAD_HALF - 2, _LIGHTS[colour])
    x, y = _point(approach_name, line + 5, ROAD_HALF + 16)
    centre = (round(x), round(y))
    cv2.circle(frame, centre, 12, (40, 36, 34), -1, cv2.LINE_AA)
    cv2.circle(frame, centre, 8, _LIGHTS[colour], -1, cv2.LINE_AA)


def _draw_background():
    frame = np.full((HEIGHT, WIDTH, 3), (196, 212, 205), np.uint8)
    cx, cy = CENTRE
    pavement, road, line = (214, 220, 222), (92, 86, 82), (225, 228, 230)
    for half, colour in ((ROAD_HALF + 12, pavement), (ROAD_HALF, road)):
        cv2.rectangle(frame, (cx - half, 0), (cx + half, HEIGHT), colour, -1)
        cv2.rectangle(frame, (0, cy - half), (WIDTH, cy + half), colour, -1)
    cv2.rectangle(frame, (cx - ROAD_HALF, cy - ROAD_HALF), (cx + ROAD_HALF, cy + ROAD_HALF), road, -1)

    for name in HEADING:
        end = (cy if HEADING[name][0] == 0 else cx) - ROAD_HALF - STOP_GAP
        _rect(frame, name, 0, end, -1, 1, line)                     # centre line
        for start in range(0, int(end) - 20, 34):                   # lane dashes
            for side in (LANE + 2, -LANE - 2):
                _rect(frame, name, start, start + 16, side - 1, side, (150, 148, 146))
        for stripe in range(-ROAD_HALF + 5, ROAD_HALF - 4, 12):     # zebra crossing
            _rect(frame, name, end + 9, end + STOP_GAP + 6, stripe, stripe + 6, line)

    for (x, y), name in {
        (cx - ROAD_HALF - 78, 34): "North", (cx + ROAD_HALF + 22, HEIGHT - 20): "South",
        (18, cy + ROAD_HALF + 36): "West", (WIDTH - 62, cy - ROAD_HALF - 24): "East",
    }.items():
        cv2.putText(frame, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 84, 80), 1, cv2.LINE_AA)
    cv2.putText(frame, "Simulated traffic", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (80, 84, 80), 1, cv2.LINE_AA)
    return frame
