"""What has to hold in an episode for somebody to show it or to play it again.

`contracts.replay` looks at each value on its own; here they are looked at together. The viewer checks the same, in
`viewer/src/check.ts`, and `viewer/tests/broken.json` has the files that both refuse.
"""

import re
from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.control import Level
from swarmops.contracts.grid import NONE, Cell, Event, Heading
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.replay import Replay
from swarmops.replay.columns import values

_DIGEST: Final = re.compile(r"[0-9a-f]{16}")
_EVENTS: Final = sum(Event)


def check(replay: Replay) -> None:
    """A `ValueError` says what is wrong, and where."""
    floor = plan(replay)
    robots, steps, rules = replay.robots, replay.steps, replay.recipe.rules
    if (robots, steps) != (rules.robots, rules.episode_steps):
        raise ValueError(
            f"it says {robots} robots and {steps} steps, and its rules, {rules.robots} and {rules.episode_steps}"
        )
    _check_recipe(replay)

    flags, columns = floor.flags.ravel(), replay.columns
    shelves = int((flags == Cell.STORAGE).sum())
    for name, series, count, least, most in (
        ("cell", columns.cell, steps + 1, 0, flags.size - 1),
        ("heading", columns.heading, steps + 1, 0, max(Heading)),
        ("load", columns.load, steps + 1, -1, shelves - 1),
        ("goal", columns.goal, steps + 1, -1, flags.size - 1),
        ("events", columns.events, steps, 0, _EVENTS),
        ("energy", columns.energy, steps + 1, 0, rules.energy.capacity),
    ):
        found = values(name, series, robots, count)
        _refuse(found, (found < least) | (found > most), f"{name} is {{}}, and it goes from {least} to {most}")
        if name == "cell":
            _refuse(found, flags[found] == Cell.WALL, "cell {} is a wall")
    for number, (shelf, born, done, robot) in enumerate(replay.orders):
        delivered = born <= done <= steps and 0 <= robot < robots
        if not (0 <= shelf < shelves and 0 <= born <= steps and (delivered or done == robot == -1)):
            raise ValueError(f"order {number} cannot be: {shelf}, {born}, {done}, {robot}")


def plan(replay: Replay) -> WarehouseMap:
    """The map of an episode, if it is the one that its fingerprint says."""
    floor = replay.floor
    if sum(map(len, floor.rows)) > NONE:
        raise ValueError(f"the plan has more than the {NONE} cells that can be numbered")
    found = WarehouseMap.from_rows(floor.name, floor.rows, floor.seconds_per_step)
    if found.fingerprint != floor.sha256:
        raise ValueError("the plan is not the one whose fingerprint it carries")
    return found


def _check_recipe(replay: Replay) -> None:
    actions, digests = replay.recipe.actions, replay.recipe.digests
    if replay.author.level not in set(Level):
        raise ValueError(f"author.level: there is no level {replay.author.level}")
    for name, number in (("env", replay.recipe.env), ("episode", replay.recipe.episode)):
        if not 0 <= number < 2**53:  # from there on, a browser takes one number for another, as with the seeds
            raise ValueError(f"recipe.{name}: {number} is not from 0 to 2**53 - 1")
    if len(actions) != replay.robots:
        raise ValueError(f"recipe.actions: it is about {len(actions)} robots, and the episode has {replay.robots}")
    for robot, row in enumerate(actions):
        if len(row) != replay.steps or not (row.isascii() and row.isdecimal()):
            raise ValueError(f"recipe.actions: robot {robot} should have {replay.steps} digits")
    signed = [step for step, _ in digests]
    if signed != sorted(set(signed)) or signed[:1] != [0] or signed[-1:] != [replay.steps]:
        raise ValueError(f"recipe.digests: they go in order from step 0 to step {replay.steps}")
    for step, digest in digests:
        if not _DIGEST.fullmatch(digest):
            raise ValueError(f"recipe.digests: that of step {step} is not made of 16 hexadecimal digits")


def _refuse(found: NDArray[np.int64], wrong: NDArray[np.bool_], what: str) -> None:
    """Name the first one: in time, and among the robots of that step."""
    if wrong.any():
        step, robot = np.argwhere(wrong.T)[0].tolist()
        raise ValueError(f"robot {robot}, step {step}: {what.format(found[robot, step])}")
