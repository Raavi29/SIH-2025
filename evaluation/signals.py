# evaluation/signals.py
"""
Compares signal control on the SUMO junction in simulation.sumocfg:

  fixed timer      30 s green for each road, whatever the traffic
  best fixed       the pair of green times with the least waiting, found by trying
                   a grid on this same traffic (a well-tuned timer)
  SUMO actuated    SUMO's own detector-based controller
  GreenLight       TrafficDecisionEngine, seeing the vehicles in the last 80 m

Run: pip install eclipse-sumo traci && python -m evaluation.signals
"""

import argparse
import itertools
import json
import statistics
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import sumolib
import traci

from backend.decision_engine import (
    SignalController,
    SignalPhase,
    TrafficDecisionEngine,
)

ROOT = Path(__file__).resolve().parent.parent
STEP = 0.5
END = 4200  # ten minutes after the last arrival, so everyone gets through
PHASE_INDEX = {
    SignalPhase.NORTH_SOUTH_GREEN: 0,
    SignalPhase.NORTH_SOUTH_YELLOW: 1,
    SignalPhase.EAST_WEST_GREEN: 2,
    SignalPhase.EAST_WEST_YELLOW: 3,
    SignalPhase.ALL_RED: 4,
}
APPROACHES = ("north", "south", "east", "west")
GRID = (10, 15, 20, 30, 40)


def drive_fixed(ns_green, ew_green):
    logic = traci.trafficlight.getAllProgramLogics("J1")
    logic = next(program for program in logic if program.programID == "greenlight")
    logic.phases[0].duration, logic.phases[2].duration = ns_green, ew_green
    for phase in (logic.phases[0], logic.phases[2]):
        phase.minDur = phase.maxDur = phase.duration
    traci.trafficlight.setProgramLogic("J1", logic)
    while traci.simulation.getTime() < END:
        traci.simulationStep()


def drive_actuated():
    logic = traci.trafficlight.getAllProgramLogics("J1")
    logic = next(program for program in logic if program.programID == "greenlight")
    logic.type, logic.programID = 3, "actuated"  # 3 = actuated by detectors
    for phase in (logic.phases[0], logic.phases[2]):
        phase.minDur, phase.maxDur = 10, 60
    traci.trafficlight.setProgramLogic("J1", logic)
    while traci.simulation.getTime() < END:
        traci.simulationStep()


def drive_greenlight():
    signal, engine = SignalController(), TrafficDecisionEngine(["J1"])
    shown = None
    while traci.simulation.getTime() < END:
        counts = {
            approach: sum(
                traci.lanearea.getLastStepVehicleNumber(f"{approach}_view_{lane}") for lane in (0, 1)
            )
            for approach in APPROACHES
        }
        decision = engine.process_intersection("J1", {
            "lane_counts": counts,
            "current_phase": signal.phase,
            "phase_elapsed_time": signal.elapsed,
        })
        if decision["action"] == "switch_phase":
            signal.switch()
        if signal.phase != shown:
            shown = signal.phase
            traci.trafficlight.setPhase("J1", PHASE_INDEX[shown])
            traci.trafficlight.setPhaseDuration("J1", 10_000)
        traci.simulationStep()
        signal.tick(STEP)


CONTROLLERS = {"fixed": drive_fixed, "actuated": drive_actuated, "greenlight": drive_greenlight}


def run(job):
    """One simulated hour. Returns average waiting and delay per vehicle, in seconds."""
    controller, args, seed, scale = job
    with tempfile.TemporaryDirectory() as folder:
        trips = Path(folder) / "trips.xml"
        traci.start([
            sumolib.checkBinary("sumo"), "-c", str(ROOT / "simulation.sumocfg"),
            "--seed", str(seed), "--scale", str(scale), "--end", str(END), "--no-step-log", "--no-warnings",
            "--tripinfo-output", str(trips), "--tripinfo-output.write-unfinished",
        ])
        CONTROLLERS[controller](*args)
        traci.close()
        rows = ET.parse(trips).getroot().findall("tripinfo")
    return {
        "waiting": statistics.mean(float(r.get("waitingTime")) for r in rows),
        "delay": statistics.mean(float(r.get("timeLoss")) for r in rows),
        "vehicles": len(rows),
        "unfinished": sum(float(r.get("arrival")) < 0 for r in rows),
    }


def summary(results):
    """A run counts as jammed when vehicles were still stuck ten minutes after the last arrival."""
    waits = [r["waiting"] for r in results]
    return {
        "waiting_s": round(statistics.mean(waits), 1),
        "waiting_median_s": round(statistics.median(waits), 1),
        "waiting_sd": round(statistics.stdev(waits), 1),
        "delay_s": round(statistics.mean(r["delay"] for r in results), 1),
        "vehicles": sum(r["vehicles"] for r in results),
        "jammed_runs": sum(r["unfinished"] > 0 for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare signal control in SUMO")
    parser.add_argument("--seeds", type=int, default=10, help="simulated hours per controller")
    parser.add_argument("--scale", type=float, default=1.0, help="1.5 = half as much traffic again")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    # Tune the timer on other random traffic than the comparison uses.
    tuning_seeds, test_seeds = range(101, 104), range(1, args.seeds + 1)

    with ProcessPoolExecutor(args.workers) as pool:
        pairs = list(itertools.product(GRID, GRID))
        jobs = [("fixed", pair, seed, args.scale) for pair in pairs for seed in tuning_seeds]
        waits = [r["waiting"] for r in pool.map(run, jobs)]
        n = len(tuning_seeds)
        best = min(pairs, key=lambda p: sum(waits[pairs.index(p) * n:(pairs.index(p) + 1) * n]))

        table = {}
        for name, controller, options in (
            ("Fixed timer, 30 s each", "fixed", (30, 30)),
            (f"Best fixed timer, {best[0]} s and {best[1]} s", "fixed", best),
            ("SUMO actuated", "actuated", ()),
            ("GreenLight", "greenlight", ()),
        ):
            table[name] = summary(list(pool.map(run, [(controller, options, s, args.scale) for s in test_seeds])))

    print(f"{'Control':<34}{'Waiting (s)':>14}{'Delay (s)':>12}{'Median (s)':>12}{'Jammed runs':>13}")
    for name, row in table.items():
        waiting = f"{row['waiting_s']} ± {row['waiting_sd']}"
        print(f"{name:<34}{waiting:>14}{row['delay_s']:>12}{row['waiting_median_s']:>12}{row['jammed_runs']:>13}")
    out = ROOT / "evaluation" / f"signals_x{args.scale:g}.json"
    out.write_text(json.dumps({"scale": args.scale, "seeds": args.seeds, "results": table}, indent=2) + "\n")
    print(f"Saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
