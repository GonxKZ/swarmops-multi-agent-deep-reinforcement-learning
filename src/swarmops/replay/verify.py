"""Plays a recorded episode again and says where it stops being the one of the file."""

from typing import NamedTuple

import numpy as np
from pydantic import ValidationError

from swarmops.contracts.grid import Event
from swarmops.contracts.replay import Replay
from swarmops.contracts.simulation import Batch, Simulator, StepArrays
from swarmops.replay.check import plan
from swarmops.replay.columns import on_the_plan, or_none, values
from swarmops.replay.files import first_mistake
from swarmops.simulators import SIMULATORS


class Difference(NamedTuple):
    step: int  # of the state where it is seen: what a robot does in step t changes state t + 1
    what: str


def verify(replay: Replay) -> Difference | None:
    """The first thing that comes out another way, or None if the episode is the same.

    It looks at the digests, which sum up the whole state, and at all that the viewer shows, save the goals: those were
    chosen by a dispatcher that does not play here.
    """
    simulator, robots, steps = _open(replay), replay.robots, replay.steps
    width = simulator.layout.width
    said = {
        name: values(name, getattr(replay.columns, name), robots, count)
        for name, count in (
            ("events", steps),
            ("cell", steps + 1),
            ("heading", steps + 1),
            ("load", steps + 1),
            ("energy", steps + 1),
        )
    }
    digits = np.frombuffer("".join(replay.recipe.actions).encode(), np.uint8).reshape(robots, steps)
    actions = np.ascontiguousarray(digits.T - ord("0"))
    digests = dict(replay.recipe.digests)
    events, wait = np.zeros((1, robots), np.uint32), np.zeros((1, robots), np.uint32)
    delivered: list[tuple[int, ...]] = []
    for t in range(steps + 1):
        state = simulator.state
        now = {
            "cell": on_the_plan(state.cells[0], simulator.layout, width),
            "heading": state.headings[0],
            "load": or_none(state.loads[0]),
            "energy": state.energy[0],
        }
        for name, mine in ({"events": events[0]} | now if t else now).items():
            theirs = said[name][:, t - 1 if name == "events" else t]
            if (other := np.flatnonzero(mine != theirs)).size:
                robot = int(other[0])
                here, there = (_say(name, int(value[robot])) for value in (mine, theirs))
                return Difference(t, f"robot {robot}: {name} is {here}, and the file says {there}")
        if t in digests and (digest := f"{simulator.digest(0):016x}") != digests[t]:
            return Difference(t, f"the digest is {digest}, and the file says {digests[t]}")
        if t < steps:
            simulator.step(actions[t : t + 1], StepArrays(events=events, wait=wait))
            delivered.extend(
                (int(now["load"][robot]), t + 1 - int(wait[0, robot]), t + 1, robot)
                for robot in np.flatnonzero(events[0] & Event.DELIVERED).tolist()
            )
    return _first_order(replay, delivered + [(*order, -1, -1) for order in simulator.orders(0).tolist()])


def _say(name: str, value: int) -> str:
    """Events are bits, and nobody reads bits."""
    return str(value) if name != "events" else Event(value).name or "none"


def _open(replay: Replay) -> Simulator:
    """The simulator of the episode, about to play it. A `ValueError` if it is not here or if it plays another game."""
    recipe, player = replay.recipe, replay.author.players.simulator
    batch = Batch(first_env=recipe.env, seed=recipe.seed, demand_seed=recipe.demand_seed)
    try:
        simulator = SIMULATORS.build(player)(recipe.rules, batch, [plan(replay)])
    except ValidationError as error:
        raise ValueError(f"simulator {player.name!r}: {first_mistake(error)}") from error
    if simulator.rules_version != recipe.rules_version:
        raise ValueError(
            f"it was played with version {recipe.rules_version} of the rules of the game, and {player.name!r} follows"
            f" version {simulator.rules_version}: the same actions would give another episode"
        )
    simulator.restart(0, recipe.episode)
    return simulator


def _first_order(replay: Replay, orders: list[tuple[int, ...]]) -> Difference | None:
    """Deliveries in order, and then what nobody has delivered."""
    for number, (mine, theirs) in enumerate(zip(orders, replay.orders, strict=False)):
        if mine != theirs:
            step = replay.steps if mine[2] == -1 else mine[2]
            return Difference(step, f"order {number} is {mine}, and the file says {theirs}")
    if len(orders) != len(replay.orders):
        return Difference(replay.steps, f"there are {len(orders)} orders, and the file says {len(replay.orders)}")
    return None
