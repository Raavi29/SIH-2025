# backend/decision_engine.py
"""
Signal decisions for a four-way junction.

Two pieces:
  SignalController       keeps the lights: which phase is on, for how long,
                         and the yellow / all-red steps between greens.
  TrafficDecisionEngine  looks at the traffic and says whether to hold the
                         current green, extend it, or switch.

Lanes are named after the approach the traffic comes from (north, south, east,
west). "north_1" and "north_2" also work and are treated as part of "north".
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class SignalPhase(str, Enum):
    NORTH_SOUTH_GREEN = "north_south_green"
    NORTH_SOUTH_YELLOW = "north_south_yellow"
    EAST_WEST_GREEN = "east_west_green"
    EAST_WEST_YELLOW = "east_west_yellow"
    ALL_RED = "all_red"


GREEN_PHASES = (SignalPhase.NORTH_SOUTH_GREEN, SignalPhase.EAST_WEST_GREEN)

APPROACHES = {
    SignalPhase.NORTH_SOUTH_GREEN: ("north", "south"),
    SignalPhase.EAST_WEST_GREEN: ("east", "west"),
}

_YELLOW_AFTER = {
    SignalPhase.NORTH_SOUTH_GREEN: SignalPhase.NORTH_SOUTH_YELLOW,
    SignalPhase.EAST_WEST_GREEN: SignalPhase.EAST_WEST_YELLOW,
}


@dataclass(frozen=True)
class SignalTiming:
    """All times in seconds."""

    min_green: float = 10.0
    max_green: float = 60.0
    yellow: float = 3.0
    all_red: float = 2.0
    startup_lost: float = 4.0      # time before the queue starts to move well
    seconds_per_vehicle: float = 2.0  # one vehicle leaving, per traffic lane
    lanes_per_approach: int = 2
    extension: float = 4.0         # one "extend_green" step
    safe_green: float = 5.0        # shortest green, even for an ambulance


def approach_of(lane_id: str) -> str:
    return str(lane_id).lower().split("_")[0]


def other_green(phase: SignalPhase) -> SignalPhase:
    if phase == SignalPhase.NORTH_SOUTH_GREEN:
        return SignalPhase.EAST_WEST_GREEN
    return SignalPhase.NORTH_SOUTH_GREEN


def phase_serving(lane_id: str) -> Optional[SignalPhase]:
    approach = approach_of(lane_id)
    for phase, approaches in APPROACHES.items():
        if approach in approaches:
            return phase
    return None


def phase_demand(phase: SignalPhase, lane_values: Dict[str, float]) -> float:
    """Vehicles on the busiest approach of a phase. That approach sets the green."""
    totals = {approach: 0.0 for approach in APPROACHES[phase]}
    for lane_id, value in lane_values.items():
        approach = approach_of(lane_id)
        if approach in totals:
            totals[approach] += float(value)
    return max(totals.values())


def green_time_for(vehicles: float, timing: SignalTiming) -> float:
    """Green needed to clear `vehicles` from one approach, kept inside the limits."""
    needed = (
        timing.startup_lost
        + timing.seconds_per_vehicle * vehicles / timing.lanes_per_approach
    )
    return round(min(timing.max_green, max(timing.min_green, needed)), 1)


class SignalController:
    """The traffic light itself: green -> yellow -> all red -> next green."""

    def __init__(self, timing: SignalTiming = SignalTiming()):
        self.timing = timing
        self.phase = SignalPhase.NORTH_SOUTH_GREEN
        self.elapsed = 0.0
        self._next_green = SignalPhase.EAST_WEST_GREEN

    def switch(self):
        """End the current green. Ignored while the lights are already changing."""
        if self.phase in GREEN_PHASES:
            self._next_green = other_green(self.phase)
            self._enter(_YELLOW_AFTER[self.phase])

    def tick(self, dt: float) -> bool:
        """Advance time. Returns True on the step where a new green starts."""
        self.elapsed += dt
        if self.phase in GREEN_PHASES:
            return False
        if self.phase == SignalPhase.ALL_RED:
            if self.elapsed >= self.timing.all_red:
                self._enter(self._next_green)
                return True
        elif self.elapsed >= self.timing.yellow:
            self._enter(SignalPhase.ALL_RED)
        return False

    def lights(self) -> Dict[str, str]:
        """Colour shown to each approach."""
        colours = {"north": "red", "south": "red", "east": "red", "west": "red"}
        for green, approaches in APPROACHES.items():
            if self.phase == green:
                colour = "green"
            elif self.phase == _YELLOW_AFTER[green]:
                colour = "yellow"
            else:
                continue
            for approach in approaches:
                colours[approach] = colour
        return colours

    def _enter(self, phase: SignalPhase):
        self.phase = phase
        self.elapsed = 0.0


class TrafficDecisionEngine:
    """
    Rules, in order:
      1. While the lights are changing, wait.
      2. An emergency vehicle gets its green as soon as it is safe.
      3. Every green lasts at least min_green and at most max_green.
      4. If nobody is waiting on the other road, stay green.
      5. If the green road is empty and the other is not, switch early.
      6. When the planned green is over, extend while the green road still has
         more vehicles than the other one. Otherwise switch.
    """

    def __init__(self, intersection_ids: List[str], timing: SignalTiming = SignalTiming()):
        self.intersection_ids = list(intersection_ids)
        self.timing = timing
        self._planned: Dict[str, Dict] = {}  # intersection -> green being served

    def plan_green_times(self, lane_values: Dict[str, float]) -> Dict[str, float]:
        """Planned green per lane, from the vehicles on each approach."""
        plan = {}
        for lane_id in lane_values:
            phase = phase_serving(lane_id)
            if phase is not None:
                plan[lane_id] = green_time_for(phase_demand(phase, lane_values), self.timing)
        return plan

    def process_intersection(self, intersection_id: str, state: Dict) -> Dict:
        if intersection_id not in self.intersection_ids:
            raise KeyError(f"Unknown intersection: {intersection_id}")

        phase = SignalPhase(state["current_phase"])
        elapsed = float(state["phase_elapsed_time"])
        counts = state["lane_counts"]
        green_times = self.plan_green_times(counts)

        if phase not in GREEN_PHASES:
            self._planned.pop(intersection_id, None)
            return self._decision("no_change", "lights_changing", phase, 0.0, green_times)

        serving = phase_demand(phase, counts)
        waiting = phase_demand(other_green(phase), counts)
        planned = self._planned_green(intersection_id, phase, serving)
        t = self.timing

        def decide(action, reason, **extra):
            return self._decision(action, reason, phase, planned["seconds"], green_times, **extra)

        emergency = self._emergency_lane(state.get("priority_vehicles", []))
        if emergency is not None:
            if phase_serving(emergency) == phase:
                planned["seconds"] = max(planned["seconds"], elapsed + t.extension)
                return decide("extend_green", "emergency_vehicle", priority_lane=emergency)
            if elapsed >= t.safe_green:
                return decide("immediate_green", "emergency_vehicle", priority_lane=emergency)
            return decide("no_change", "emergency_waiting_for_safe_green", priority_lane=emergency)

        if elapsed < t.min_green:
            return decide("no_change", "minimum_green")
        if waiting == 0:
            planned["seconds"] = max(planned["seconds"], elapsed)
            return decide("no_change", "other_road_empty")
        if elapsed >= t.max_green:
            return decide("switch_phase", "maximum_green")
        if serving == 0:
            return decide("switch_phase", "green_road_empty")
        if elapsed < planned["seconds"]:
            return decide("no_change", "planned_green")
        if serving > waiting:
            planned["seconds"] = min(t.max_green, planned["seconds"] + t.extension)
            return decide("extend_green", "queue_still_clearing")
        return decide("switch_phase", "planned_green_over")

    def _planned_green(self, intersection_id: str, phase: SignalPhase, demand: float) -> Dict:
        """Fix the green time when a phase starts, so it doesn't drift as cars leave."""
        planned = self._planned.get(intersection_id)
        if planned is None or planned["phase"] != phase:
            planned = {"phase": phase, "seconds": green_time_for(demand, self.timing)}
            self._planned[intersection_id] = planned
        return planned

    @staticmethod
    def _emergency_lane(vehicles: List[Dict]) -> Optional[str]:
        for vehicle in vehicles:
            lane = vehicle.get("lane")
            if lane and phase_serving(lane) is not None:
                return lane
        return None

    @staticmethod
    def _decision(action, reason, phase, planned_green, green_times, **extra) -> Dict:
        return {
            "action": action,
            "reason": reason,
            "signal_timing": {"phase": phase.value, "green_time": round(planned_green, 1)},
            "green_times": green_times,
            **extra,
        }
