"""What the planners lose to the others, how near the best they are and what they cost: the numbers of
docs/planificadores.md. The maps of RWARE and the arbiter come from the tests.

    PYTHONPATH=tests uv run python benchmarks/planning/run.py deliveries optimum exits searches crowds
    PYTHONPATH=tests uv run python benchmarks/planning/run.py time

Each measurement prints a table and leaves it in a file next to this one, with the code, the machine and the libraries
that it comes from. All of them but `time` give the same on any machine.
"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from controllers.match import Match, build
from controllers.optimum import FLOORS, best, race
from published import floor_plan

from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.simulation import Batch, Rules
from swarmops.provenance import describe

type Rows = list[dict[str, Any]]

SEED, STEPS = 1, 500
PLANNERS = ("cooperative", "inheritance", "prioritized")


def match(
    size: str, robots: int, episodes: int, controller: str, simulator: str = "reference", **options: Any
) -> Match:
    """With the rules of RWARE and as many open orders as robots."""
    rules = Rules(robots=robots, open_orders=robots, reissue_lifted=True, episode_steps=STEPS)
    batch = Batch(envs=episodes, seed=SEED, demand_seed=SEED)
    return Match(build(controller, **options), rules, batch, [floor_plan(size)], simulator=simulator)


def deliveries() -> Rows:
    """Against robots that go through one another. An episode stops if its second half delivers nothing."""
    alone = {"cooperative, waits without a plan": {"fallback": "wait"}}
    alone["cooperative, and keeps no cells"] = {"fallback": "wait", "reserve": 0}
    episodes, rows = 20, []
    for size in ("tiny", "small"):
        cases = [("no interference", match(size, 4, episodes, "uncoordinated", "ghost"))]
        cases += [(name, match(size, 4, episodes, name)) for name in PLANNERS]
        cases += [(name, match(size, 4, episodes, "cooperative", **options)) for name, options in alone.items()]
        cases += [("uncoordinated", match(size, 4, episodes, "uncoordinated"))]
        best_mean = 0.0
        for name, game in cases:
            game.play(STEPS // 2)
            halfway = game.delivered
            game.play(STEPS - STEPS // 2)
            total, notes = game.delivered, [game.controller.notes(env) for env in range(episodes)]
            best_mean = best_mean or float(total.mean())
            rows.append(
                {
                    "map": size,
                    "controller": name,
                    "deliveries": round(float(total.mean()), 1),
                    "interval_95": round(1.96 * float(total.std(ddof=1)) / episodes**0.5, 1),
                    "lost_percent": round(100 * (1 - float(total.mean()) / best_mean), 1),
                    "stopped": int((total == halfway).sum()),
                    **{key: sum(note[key] for note in notes) for key in notes[0]},
                }
            )
    return rows


def optimum() -> Rows:
    """In small drawings, against the exact best of the whole team, from the starts where there is a way for everybody.
    The extra steps are counted only when they arrive."""
    rows: Rows = []
    for floor, (_, goals) in FLOORS.items():
        exact = best(floor)
        for name in PLANNERS:
            pairs = [(cost, exact.cost(start)) for start, cost in race(name, floor, 200)]
            pairs = [(cost, least) for cost, least in pairs if least is not None]
            ended = [(cost, least) for cost, least in pairs if cost is not None]
            spent, least = (sum(column) for column in zip(*ended, strict=True))
            extra = round(100 * (spent / least - 1), 1)
            same = sum(cost == least for cost, least in ended)
            row = {"drawing": floor, "robots": len(goals), "controller": name, "starts": len(pairs)}
            rows.append(row | {"arrive": len(ended), "as_the_best": same, "extra_percent": extra})
    return rows


def exits() -> Rows:
    """Priority inheritance has a guarantee where every passage between two cells is part of a ring. A loaded robot has
    the aisles and the place that it goes to, which is a dead end if there is a single way out of it."""
    rows: Rows = []
    for size in ("tiny", "small", "medium", "large"):
        flags = floor_plan(size).flags
        floor = nx.grid_2d_graph(*flags.shape)
        places = set(zip(*np.nonzero(flags & Cell.STORAGE), strict=True))
        aisles = floor.subgraph(set(floor) - places)
        row = {"map": size, "aisle_cells": len(aisles), "passages_out_of_a_ring": sum(1 for _ in nx.bridges(aisles))}
        ways = [sum(cell not in places for cell in floor[place]) for place in places]
        rows.append(row | {"places": len(places), "with_one_way_out": ways.count(1)})
    return rows


def searches() -> Rows:
    """Nodes that Dijkstra and A* open to find one way, both from the same positions: those of `cooperative`."""
    rows: Rows = []
    for size in ("tiny", "small", "medium", "large"):
        game = match(size, 4, 4, "cooperative")
        blind, guided = (build("uncoordinated", search=search) for search in ("dijkstra", "astar"))
        blind.reset(game.simulator)
        guided.reset(game.simulator)
        ways, unused = 0, np.zeros_like(game.actions)
        for _ in range(200):
            actions = game.decide()
            for search in (blind, guided):
                search.act(game.simulator, game.step, game.goals, unused)
            ways += int(((game.goals.cell != NONE) & (game.goals.cell != game.simulator.state.cells)).sum())
            game.simulator.step(actions, game.step)
        opened = [sum(search.notes(env)["opened_nodes"] for env in range(4)) / ways for search in (blind, guided)]
        rows.append({"map": size, "ways": ways, "dijkstra": round(opened[0], 1), "astar": round(opened[1], 1)})
    return rows


def crowds() -> Rows:
    """What a decision of `cooperative` opens as the warehouse fills up."""
    rows: Rows = []
    for size in ("tiny", "small"):
        for robots in (2, 4, 8, 16):
            game, episodes = match(size, robots, 4, "cooperative"), 4
            totals = np.zeros((STEPS + 1, episodes), np.int64)
            for step in range(STEPS):
                game.play(1)
                totals[step + 1] = [game.controller.notes(env)["opened_nodes"] for env in range(episodes)]
            opened, notes = np.diff(totals, axis=0), [game.controller.notes(env) for env in range(episodes)]
            row = {"map": size, "robots": robots, "median": int(np.median(opened)), "most": int(opened.max())}
            row["percentile_99"] = int(np.percentile(opened, 99))
            rows.append(row | {key: sum(note[key] for note in notes) for key in ("failed_plans", "inherited_steps")})
    return rows


def times() -> Rows:
    """Milliseconds of a decision, with one warehouse and one thread. They mean something only when the clock of the
    processor, which the file says, is not held back."""
    rows: Rows = []
    for size in ("tiny", "small"):
        for robots in (4, 16):
            for name in (*PLANNERS, "uncoordinated"):
                game, spent = match(size, robots, 1, name), np.zeros(STEPS)
                for step in range(STEPS):
                    game.decide()
                    start = time.perf_counter()
                    game.controller.act(game.simulator, game.step, game.goals, game.actions)
                    spent[step] = 1e3 * (time.perf_counter() - start)
                    game.simulator.step(game.actions, game.step)
                row = {
                    "map": size,
                    "robots": robots,
                    "controller": name,
                    "median_ms": round(float(np.median(spent)), 3),
                }
                rows.append(row | {"percentile_99_ms": round(float(np.percentile(spent, 99)), 3)})
    return rows


MEASUREMENTS: dict[str, Callable[[], Rows]] = {
    "deliveries": deliveries,
    "optimum": optimum,
    "exits": exits,
    "searches": searches,
    "crowds": crowds,
    "time": times,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="+", choices=MEASUREMENTS)
    for name in parser.parse_args().what:
        start = time.perf_counter()
        rows = MEASUREMENTS[name]()
        columns = list(dict.fromkeys(key for row in rows for key in row))
        print(f"\n{name}\n\n| {' | '.join(columns)} |\n|{'---|' * len(columns)}")
        for row in rows:
            print(f"| {' | '.join(str(row.get(column, '')) for column in columns)} |")
        maps = {row["map"]: floor_plan(row["map"]).fingerprint for row in rows if "map" in row}
        result = {
            "command": f"PYTHONPATH=tests uv run python benchmarks/planning/run.py {name}",
            "seed": SEED,
            "maps": maps,
            "seconds": round(time.perf_counter() - start, 1),
            "environment": describe().model_dump(mode="json"),
            "rows": rows,
        }
        path = Path(__file__).with_name(f"{name}.json")
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
