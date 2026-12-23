import pytest

from backend.decision_engine import (
    SignalController,
    SignalPhase,
    SignalTiming,
    TrafficDecisionEngine,
    green_time_for,
)

TIMING = SignalTiming()
NS, EW = SignalPhase.NORTH_SOUTH_GREEN, SignalPhase.EAST_WEST_GREEN


def decide(engine, elapsed, phase=NS, priority=(), **counts):
    lanes = {"north": 0, "south": 0, "east": 0, "west": 0, **counts}
    return engine.process_intersection("j", {
        "lane_counts": lanes,
        "current_phase": phase,
        "phase_elapsed_time": elapsed,
        "priority_vehicles": list(priority),
    })


@pytest.fixture
def engine():
    return TrafficDecisionEngine(["j"])


def test_lights_go_through_yellow_and_all_red_before_the_other_road_gets_green():
    signal, seen = SignalController(), []
    signal.switch()
    for _ in range(60):
        colours = signal.lights()
        assert not (colours["north"] != "red" and colours["east"] != "red")
        if not seen or seen[-1] != signal.phase:
            seen.append(signal.phase)
        signal.tick(0.1)
    assert seen == [SignalPhase.NORTH_SOUTH_YELLOW, SignalPhase.ALL_RED, EW]


def test_switch_is_ignored_while_the_lights_are_changing():
    signal = SignalController()
    signal.switch()
    signal.tick(1)
    signal.switch()
    assert signal.phase == SignalPhase.NORTH_SOUTH_YELLOW
    assert signal.elapsed == 1


def test_green_time_grows_with_traffic_and_stays_inside_the_limits():
    assert green_time_for(0, TIMING) == TIMING.min_green
    assert green_time_for(20, TIMING) == 24
    assert green_time_for(500, TIMING) == TIMING.max_green


def test_busier_road_is_planned_a_longer_green(engine):
    plan = engine.plan_green_times({"north": 3, "south": 20, "east": 5, "west": 12})
    assert plan["north"] == plan["south"] == 24
    assert plan["east"] == plan["west"] == 16


def test_numbered_lanes_count_towards_their_approach(engine):
    plan = engine.plan_green_times({"north_1": 10, "north_2": 10, "east": 0})
    assert plan == {"north_1": 24, "north_2": 24, "east": TIMING.min_green}


def test_minimum_green_is_kept(engine):
    assert decide(engine, 3, north=0, east=15)["action"] == "no_change"


def test_empty_road_gives_way_early(engine):
    decide(engine, 0, north=20, east=5)
    out = decide(engine, 12, north=0, east=5)
    assert (out["action"], out["reason"]) == ("switch_phase", "green_road_empty")


def test_green_stays_when_nobody_waits_on_the_other_road(engine):
    assert decide(engine, 500, north=2)["action"] == "no_change"


def test_long_queue_is_extended_then_cut_at_the_maximum(engine):
    decide(engine, 0, north=8, east=3)
    assert decide(engine, 12, north=9, east=3)["action"] == "extend_green"
    out = decide(engine, TIMING.max_green, north=9, east=3)
    assert (out["action"], out["reason"]) == ("switch_phase", "maximum_green")


def test_ambulance_on_the_red_road_gets_green_after_the_safe_minimum(engine):
    ambulance = [{"id": 1, "class": "ambulance", "lane": "east"}]
    assert decide(engine, 2, north=9, east=1, priority=ambulance)["action"] == "no_change"
    out = decide(engine, 6, north=9, east=1, priority=ambulance)
    assert (out["action"], out["priority_lane"]) == ("immediate_green", "east")


def test_ambulance_on_the_green_road_keeps_the_green(engine):
    ambulance = [{"id": 1, "class": "ambulance", "lane": "north"}]
    out = decide(engine, TIMING.max_green + 5, north=2, east=20, priority=ambulance)
    assert out["action"] == "extend_green"


def test_unknown_junction_is_an_error(engine):
    with pytest.raises(KeyError):
        engine.process_intersection("elsewhere", {})
