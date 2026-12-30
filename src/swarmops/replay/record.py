"""Writes an episode down: how to play it again, and what happened in it."""

from functools import cache

import numpy as np

from swarmops import provenance
from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.replay import Author, Columns, Floor, Recipe, Replay
from swarmops.replay.columns import differences, on_the_plan, or_none


def record(trace: EpisodeTrace, author: Author, rules_version: int) -> Replay:
    """`rules_version` is that of the simulator that played: a trace does not know it."""
    scenario, floor, layout = trace.scenario, trace.floor, trace.layout
    steps, robots = trace.actions.shape
    width = floor.flags.shape[1]
    package, commit = _program()
    # Every action that does not exist does the same, nothing, and a digit is all the room there is.
    digits = (np.minimum(trace.actions, 9) + ord("0")).T
    return Replay(
        recipe=Recipe(
            package=package,
            commit=commit,
            rules_version=rules_version,
            rules=trace.rules,
            seed=scenario.seed,
            demand_seed=scenario.demand_seed,
            env=scenario.env,
            episode=scenario.episode,
            actions=tuple(row.tobytes().decode("ascii") for row in digits),
            digests=tuple((step, f"{digest:016x}") for step, digest in trace.digests),
        ),
        author=author,
        floor=Floor(
            name=floor.name, sha256=floor.fingerprint, rows=floor.rows, seconds_per_step=floor.seconds_per_step
        ),
        robots=robots,
        steps=steps,
        columns=Columns(
            cell=differences(on_the_plan(trace.cells, layout, width)),
            heading=differences(trace.headings),
            load=differences(or_none(trace.loads)),
            goal=differences(on_the_plan(trace.goals, layout, width)),
            events=differences(trace.events),
            energy=differences(trace.energy),
        ),
        orders=tuple((shelf, born, done, robot) for shelf, born, done, robot in trace.orders.tolist()),
    )


@cache
def _program() -> tuple[str, str]:
    """Version and commit of the code that is running, as `git describe` would put it if it has been changed."""
    here = provenance.describe()
    return here.package, f"{here.commit}-dirty" if here.dirty and here.commit != "unknown" else here.commit
