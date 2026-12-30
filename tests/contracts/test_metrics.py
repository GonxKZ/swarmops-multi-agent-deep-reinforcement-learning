"""What every registered metric has to do. A new one is tested by being there."""

import math
from dataclasses import fields, replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from pydantic import JsonValue
from recording import Restless, open_game, record
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeRow, EpisodeTrace, Metric, Players
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.metrics import METRICS
from swarmops.evaluation.runner import play
from swarmops.simulators import SIMULATORS

EXAMPLES: dict[str, dict[str, JsonValue]] = {}  # options of a metric that cannot be built without them

every_metric = pytest.mark.parametrize("name", METRICS.names())


def build(name: str) -> Metric:
    return METRICS.build(Component(name=name, options=EXAMPLES.get(name, {})))


@pytest.fixture(scope="module")
def trace(drawn_maps: dict[str, WarehouseMap]) -> EpisodeTrace:
    rules = Rules(robots=3, open_orders=6, arrivals_per_step=0.2, episode_steps=120)
    return record(Game(rules, Batch(), [drawn_maps["open"]], np.zeros((0, 1, 3), np.uint8)))[0]


@pytest.mark.parametrize("simulator", ["reference", "ghost"])
@settings(deadline=None, max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(game=games())
def test_whatever_the_episode_a_row_can_be_written(simulator: str, game: Game) -> None:
    """Nobody may have delivered anything, or moved at all: what is not defined then is left out. With `ghost` there
    may be several robots in a cell."""
    solid, suite = open_game(game)
    warehouse = SIMULATORS.build(Component(name=simulator))(solid.rules, solid.batch, solid.maps)
    (trace,) = play(warehouse, DISPATCHERS.build(Component(name="nearest")), Restless(), suite)
    players = Players(simulator=Component(name="a"), dispatcher=Component(name="b"), controller=Component(name="c"))
    for name in METRICS.names():
        values = dict(build(name)(trace))
        assert all(math.isfinite(value) for value in values.values()), name
        row = EpisodeRow(
            scenario=trace.scenario, players=players, rules_fingerprint=trace.rules.fingerprint(), metrics=values
        )
        assert EpisodeRow.model_validate_json(row.model_dump_json()) == row


@every_metric
def test_it_measures_something_and_leaves_the_trace_alone(name: str, trace: EpisodeTrace) -> None:
    def content() -> list[object]:
        values = [getattr(trace, field.name) for field in fields(trace)]
        return [value.tobytes() if isinstance(value, np.ndarray) else value for value in values]

    before, metric = content(), build(name)
    values = metric(trace)
    assert values
    assert metric(trace) == values
    assert content() == before


@every_metric
def test_it_does_not_depend_on_the_other_maps(name: str, trace: EpisodeTrace) -> None:
    """In a batch with a wider map, the cells of the same episode have other numbers."""
    maps = [trace.floor, WarehouseMap.from_rows("wide", ["X" * 9 + "...." * 4 + "G"] * 7)]
    rules, nothing = trace.rules, np.zeros((0, 2, 3), np.uint8)
    wide = record(Game(rules, Batch(2), maps, nothing))[0]
    assert wide.cells.tolist() != trace.cells.tolist()
    wide = replace(wide, decision_ms=trace.decision_ms)
    assert build(name)(wide) == pytest.approx(build(name)(trace))


def test_no_two_metrics_use_the_same_name(trace: EpisodeTrace) -> None:
    """The values of all of them go together in one row."""
    names = [key for name in METRICS.names() for key in build(name)(trace)]
    assert len(names) == len(set(names))
