"""What the planners promise, with the simulator of reference as the judge."""

from typing import Any

import numpy as np
import pytest
from controllers.match import Match, build
from hypothesis import HealthCheck, given, settings
from numpy.typing import NDArray
from pydantic import JsonValue
from strategies import Game, games

from swarmops.contracts.grid import CANCELLED, Event
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules

every_planner = pytest.mark.parametrize("name", ["cooperative", "inheritance", "prioritized"])
relaxed = settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])


@every_planner
@relaxed
@given(game=games(maps=2, envs=2))
def test_the_rules_never_stop_a_robot(name: str, game: Game) -> None:
    """Neither another one, nor the map, nor the lack of energy. Faults are the exception: they are drawn when the
    actions are already known, and whoever follows a robot that breaks down in this very step runs into it."""
    match = Match(build(name), game.rules, game.batch, game.maps)
    for _ in range(game.rules.episode_steps):
        match.play(1)
        broken = (match.events & Event.FAULT).any(axis=1)
        assert not (match.events[~broken] & (CANCELLED | Event.DEPLETED | Event.INVALID)).any()


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("cooperative", {}),
        ("cooperative", {"nodes": 60}),
        ("prioritized", {}),
        ("prioritized", {"nodes": 20}),
        ("inheritance", {}),
        ("uncoordinated", {"search": "dijkstra"}),
        ("uncoordinated", {"search": "astar"}),
    ],
)
def test_nothing_depends_on_the_threads(
    name: str, options: dict[str, JsonValue], drawn_maps: dict[str, WarehouseMap]
) -> None:
    """Nor on the time that it takes: the limit is in nodes."""
    rules = Rules(robots=4, open_orders=2, episode_steps=80)

    def play(threads: int) -> tuple[NDArray[np.uint8], list[dict[str, int]]]:
        batch = Batch(envs=7, seed=3, threads=threads)
        match = Match(build(name, **options), rules, batch, [drawn_maps["crowded"], drawn_maps["open"]])
        actions = np.zeros((rules.episode_steps, 7, 4), np.uint8)
        for row in actions:
            row[:] = match.decide()
            match.simulator.step(row, match.step)
        return actions, [dict(match.controller.notes(env)) for env in range(7)]

    actions, notes = play(1)
    if "nodes" in options:
        assert sum(note["failed_plans"] for note in notes) > 0, "the limit is so high that it is never reached"
    for threads in (1, 2, 4):
        again, counted = play(threads)
        np.testing.assert_array_equal(again, actions)
        assert counted == notes


RULES = {
    "plain": {},
    "batteries": {"energy": Energy(capacity=300)},
    "faults": {"fault_probability": 0.02, "fault_steps": 4},
    "delays": {"service_steps": 2, "lift_steps": 3},
    "nobody close behind": {"following": False},
}


@pytest.mark.parametrize("name", ["cooperative", "inheritance"])
@pytest.mark.parametrize("extra", RULES.values(), ids=RULES)
def test_they_deliver_under_every_rule(name: str, extra: dict[str, Any], drawn_maps: dict[str, WarehouseMap]) -> None:
    rules = Rules(robots=3, open_orders=3, episode_steps=200, **extra)
    match = Match(build(name), rules, Batch(envs=6), [drawn_maps["open"]])
    match.play(rules.episode_steps)
    assert match.delivered.min() >= 10
