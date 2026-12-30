"""How many steps per second the engine plays, and how many RWARE 2.0.0 does.

    uv run python benchmarks/engine/against_rware.py

They take turns in one process, on the same maps and with the same actions, so both of them meet the same clock and the
same neighbours. It measures time of processor and not of the wall, and what counts is the ratio of each turn.

The result goes to results/engine/speed.json, unless the processor was running slower than it should: what a throttled
one does says nothing of another.
"""

import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import gymnasium
import numpy as np
import rware  # noqa: F401 - it adds its warehouses to gymnasium
from numpy.typing import NDArray

from swarmops import provenance
from swarmops.contracts.config import Component
from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.simulators import SIMULATORS

RESULT: Final = Path(__file__).parents[2] / "results" / "engine" / "speed.json"
CLOCK: Final = Path("/sys/devices/system/cpu")
ENVS: Final = 64
TURNS: Final = 9
SECONDS: Final = 0.5  # of processor, in each turn
BLOCK: Final = 32  # steps between two looks at the clock
FORWARD: Final = (0.1, 0.6, 0.1, 0.1, 0.1)  # robots that turn where they are do not meet anybody
CASES: Final = (("tiny", 2), ("tiny", 4), ("small", 4), ("medium", 8), ("large", 16))


def pace(play: Callable[[], int]) -> float:
    """Steps of a warehouse per second of processor."""
    start = time.thread_time()
    steps = play()
    while (spent := time.thread_time() - start) < SECONDS:
        steps += play()
    return steps / spent


def rware_plays(world: Any, actions: list[list[int]]) -> Callable[[], int]:
    def play() -> int:
        for chosen in actions:
            if world.step(chosen)[2]:
                world.reset()
        return len(actions)

    return play


def engine_plays(simulator: Simulator, actions: NDArray[np.uint8], out: StepArrays) -> Callable[[], int]:
    def play() -> int:
        for chosen in actions:
            simulator.step(chosen, out)
            if simulator.state.step[0] == simulator.rules.episode_steps:
                simulator.reset(out)
        return len(actions) * simulator.batch.envs

    return play


def compare(size: str, robots: int) -> dict[str, Any]:
    world: Any = gymnasium.make(f"rware-{size}-{robots}ag-v2", disable_env_checker=True).unwrapped
    world.reset(seed=0)
    flags = np.where(world.highways, 0, Cell.STORAGE).astype(np.uint8)
    for column, row in world.goals:
        flags[row, column] = Cell.STATION
    rules = Rules(robots=robots, open_orders=world.request_queue_size, episode_steps=world.max_steps)
    simulator = SIMULATORS.build(Component(name="native"))(rules, Batch(ENVS), [WarehouseMap(size, flags)])
    memory = StepArrays.allocate(ENVS, robots, rules.sensor_range, rware=True)
    vector = StepArrays(reward=memory.reward, truncated=memory.truncated, rware=memory.rware)  # what RWARE gives
    memory.rware = None  # and what a policy learns from
    simulator.reset(memory)
    actions = np.random.default_rng(0).choice(5, p=FORWARD, size=(BLOCK, ENVS, robots)).astype(np.uint8)

    players = {
        "RWARE": rware_plays(world, actions[:, 0].tolist()),
        "vector": engine_plays(simulator, actions, vector),
        "window": engine_plays(simulator, actions, memory),
    }
    paces: dict[str, list[float]] = {name: [] for name in players}
    clocks = list[int]()
    for _ in range(TURNS):
        for name, play in players.items():
            paces[name].append(pace(play))
            clocks.append(mhz())
    row: dict[str, Any] = {"map": size, "robots": robots, "RWARE": round(statistics.median(paces["RWARE"]))}
    for name in ("vector", "window"):
        times = [mine / other for mine, other in zip(paces[name], paces["RWARE"], strict=True)]
        row[name] = round(statistics.median(paces[name]))
        row[f"{name}_times_RWARE"] = [round(value) for value in (min(times), statistics.median(times), max(times))]
    return row | {"clock_mhz": [min(clocks), max(clocks)], "load": os.getloadavg()[0]}


def mhz() -> int:
    """Clock of the core on which this thread is running."""
    core = Path("/proc/self/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[36]
    return int((CLOCK / f"cpu{core}/cpufreq/scaling_cur_freq").read_text(encoding="utf-8")) // 1000


def main() -> int:
    environment, rows = provenance.describe(), list[dict[str, Any]]()
    for size, robots in CASES:
        rows.append(compare(size, robots))
        print(json.dumps(rows[-1]), flush=True)
    slowest = min(row["clock_mhz"][0] for row in rows)
    fastest = int((CLOCK / "cpu0/cpufreq/cpuinfo_max_freq").read_text(encoding="utf-8")) // 1000
    if slowest < fastest * 3 / 4:  # about what a maker promises for as long as anybody wants
        print(f"not written: the processor went down to {slowest} MHz, and it can reach {fastest}")
        return 1
    if environment.dirty:
        print("not written: there is code without a commit, and nobody could repeat it")
        return 1
    result = {"environment": environment.model_dump(), "envs": ENVS, "turns": TURNS, "steps_per_second": rows}
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
