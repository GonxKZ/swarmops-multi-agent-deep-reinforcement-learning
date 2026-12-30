"""What is kept of an episode: enough to play it again alone, and to know all that happened in it."""

import time
from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from numpy.typing import NDArray
from recording import Restless, first_difference, open_game, record
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.control import Goals
from swarmops.contracts.evaluation import EpisodeTrace, Suite
from swarmops.contracts.grid import NONE, Action, Event
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play
from swarmops.simulators import SIMULATORS

SOLID = [name for name in SIMULATORS.names() if name != "ghost"]
relaxed = settings(deadline=None, max_examples=50, suppress_health_check=[HealthCheck.too_slow])


@pytest.fixture(scope="module")
def traces(drawn_maps: dict[str, WarehouseMap]) -> list[EpisodeTrace]:
    """Four warehouses at once, in turns on a map of 10 x 5 and on one of 5 x 4."""
    rules = Rules(robots=3, open_orders=6, arrivals_per_step=0.2, episode_steps=120)
    nothing = np.zeros((0, 4, 3), np.uint8)
    return record(Game(rules, Batch(4, 4_000_001, 3, 9), [drawn_maps["open"], drawn_maps["walls"]], nothing))


@pytest.mark.parametrize("name", SOLID)
def test_an_episode_of_a_batch_comes_out_the_same_alone(name: str, traces: list[EpisodeTrace]) -> None:
    assert [trace.scenario.env for trace in traces] == [4_000_001, 4_000_002, 4_000_003, 4_000_004]
    assert [trace.scenario.map for trace in traces] == ["plan-1", "plan-0", "plan-1", "plan-0"]
    assert {(trace.layout.height, trace.layout.width) for trace in traces} == {(5, 10)}
    assert [first_difference(trace, name) for trace in traces] == [None] * 4


def test_one_action_changed_is_noticed(traces: list[EpisodeTrace]) -> None:
    trace = traces[1]
    actions = trace.actions.copy()
    turned = 60 + int(np.argmax(actions[60:, 0] == Action.FORWARD))
    actions[turned, 0] = Action.LEFT
    noticed = first_difference(replace(trace, actions=actions))
    assert noticed == (100 if turned < 100 else 120)


@relaxed
@given(game=games(maps=3, envs=3))
def test_any_episode_can_be_played_again(game: Game) -> None:
    assert [first_difference(trace) for trace in record(game)] == [None] * 3


@relaxed
@given(game=games(maps=2, envs=2))
def test_a_trace_tells_all_that_happened(game: Game) -> None:
    """Told by another warehouse, that plays the same actions on its own."""
    for trace in record(game):
        scenario, rules = trace.scenario, trace.rules
        batch = Batch(first_env=scenario.env, seed=scenario.seed, demand_seed=scenario.demand_seed)
        alone: Simulator = SIMULATORS.build(Component(name="reference"))(rules, batch, [trace.floor])
        dispatcher = DISPATCHERS.build(Component(name="nearest"))
        out, goals = StepArrays.allocate(1, rules.robots, rules.sensor_range), Goals.allocate(1, rules.robots)
        assert out.events is not None
        alone.reset(out)
        dispatcher.reset(alone)
        state, known, orders = alone.state, set[tuple[int, int]](), list[tuple[int, int, int, int]]()
        assert trace.shelf_cells.tolist() == [
            trace.layout.cell(*alone.layout.position(cell)) for cell in state.shelf_cells[0].tolist()
        ]
        for t in range(rules.episode_steps + 1):
            dispatcher.assign(alone, goals)
            cells = [trace.layout.position(cell) for cell in trace.cells[t].tolist()]
            assert cells == [alone.layout.position(cell) for cell in state.cells[0].tolist()]
            assert trace.headings[t].tolist() == state.headings[0].tolist()
            assert trace.loads[t].tolist() == state.loads[0].tolist()
            assert trace.energy[t].tolist() == state.energy[0].tolist()
            assert trace.tasks[t].tolist() == goals.task[0].tolist()
            assert trace.remaining[t].tolist() == goals.remaining[0].tolist()
            wanted = [None if cell == NONE else alone.layout.position(cell) for cell in goals.cell[0].tolist()]
            assert wanted == [None if c == NONE else trace.layout.position(c) for c in trace.goals[t].tolist()]
            if t == rules.episode_steps:
                break
            pending = [(shelf, born) for shelf, born in alone.orders(0).tolist()]
            alone.step(trace.actions[t : t + 1], out)
            assert trace.events[t].tolist() == out.events[0].tolist()
            known |= set(pending)
            for robot in np.flatnonzero(out.events[0] & Event.DELIVERED).tolist():
                shelf = int(state.loads[0, robot])
                born = min([born for asked, born in pending if asked == shelf], default=t + 1)
                orders.append((shelf, born, t + 1, robot))
        assert sorted(trace.orders.tolist()) == sorted(
            [*map(list, orders), *([shelf, born, -1, -1] for shelf, born in alone.orders(0).tolist())]
        )
        assert trace.rejected == state.rejected[0]


def test_deliveries_go_first_and_in_order(traces: list[EpisodeTrace]) -> None:
    for trace in traces:
        delivered = trace.orders[:, 2]
        done = int((delivered >= 0).sum())
        assert done > 0
        assert (np.diff(delivered[:done]) >= 0).all()
        assert (delivered[done:] == -1).all()
        assert (np.diff(trace.orders[done:, 1]) >= 0).all()


@pytest.mark.parametrize(("steps", "signed"), [(120, [0, 50, 100, 120]), (100, [0, 50, 100]), (7, [0, 7])])
def test_the_state_is_signed_every_fifty_steps(
    steps: int, signed: list[int], drawn_maps: dict[str, WarehouseMap]
) -> None:
    rules = Rules(robots=1, open_orders=1, episode_steps=steps)
    (trace,) = record(Game(rules, Batch(), [drawn_maps["open"]], np.zeros((0, 1, 1), np.uint8)))
    assert [t for t, _ in trace.digests] == signed
    assert len({digest for _, digest in trace.digests}) == len(signed)


def test_a_trace_is_a_copy(drawn_maps: dict[str, WarehouseMap]) -> None:
    rules = Rules(robots=2, open_orders=1, episode_steps=30)
    simulator, suite = open_game(Game(rules, Batch(2), [drawn_maps["open"]], np.zeros((0, 2, 2), np.uint8)))
    traces = list(play(simulator, DISPATCHERS.build(Component(name="nearest")), Restless(), suite))
    names = [field.name for field in fields(EpisodeTrace) if "NDArray" in str(field.type)]
    kept: list[NDArray[Any]] = [getattr(trace, name) for trace in traces for name in names]
    before = [array.copy() for array in kept]
    assert len(names) == 12
    simulator.reset(StepArrays())
    simulator.step(np.full((2, 2), Action.LEFT, np.uint8), StepArrays())
    for array, copy in zip(kept, before, strict=True):
        assert array.base is None  # it does not keep the memory of the whole batch alive
        np.testing.assert_array_equal(array, copy)


class Diligent(Restless):
    """Its notes are of the episode that it is playing, like those of any controller."""

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        super().reset(simulator, mask)
        self._forward = np.zeros(simulator.batch.envs, np.int64)

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        super().act(simulator, step, goals, actions)
        self._forward += (actions == Action.FORWARD).sum(axis=1)

    def notes(self, env: int) -> Mapping[str, int]:
        return {"forward": int(self._forward[env])}


class Lazy(Diligent):
    """It waits in one step out of two."""

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        super().act(simulator, step, goals, actions)
        actions[simulator.state.step % 2 == 0] = Action.WAIT


def told(trace: EpisodeTrace) -> dict[str, object]:
    """All that a trace says, but for the time that it took, written so that two of them can be compared."""
    values = {field.name: getattr(trace, field.name) for field in fields(trace) if field.name != "decision_ms"}
    values["floor"] = trace.floor.rows
    return {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in values.items()}


def test_traces_can_be_asked_for_while_something_else_is_played(drawn_maps: dict[str, WarehouseMap]) -> None:
    """Whoever compares two players scenario by scenario starts the second one with a single trace of the first."""
    rules = Rules(robots=2, open_orders=4, arrivals_per_step=0.5, episode_steps=40)
    game = Game(rules, Batch(3), [drawn_maps["open"]], np.zeros((0, 3, 2), np.uint8))

    def two_players() -> tuple[Iterator[EpisodeTrace], Iterator[EpisodeTrace]]:
        """On the same simulator, and the second one with less to do."""
        simulator, suite = open_game(game)
        dispatcher = DISPATCHERS.build(Component(name="nearest"))
        return play(simulator, dispatcher, Diligent(), suite), play(simulator, dispatcher, Lazy(), suite)

    first, second = two_players()
    apart = [list(map(told, first)), list(map(told, second))]
    assert apart[0] != apart[1]
    pairs = list(zip(*two_players(), strict=True))
    assert [[told(pair[player]) for pair in pairs] for player in range(2)] == apart


def test_a_simulator_that_has_played_gives_the_same_scenarios_again(drawn_maps: dict[str, WarehouseMap]) -> None:
    """A suite is a closed list: there is no second episode of a warehouse in it."""
    rules = Rules(robots=2, open_orders=4, arrivals_per_step=0.5, episode_steps=40)
    simulator, suite = open_game(Game(rules, Batch(3), [drawn_maps["open"]], np.zeros((0, 3, 2), np.uint8)))
    dispatcher = DISPATCHERS.build(Component(name="nearest"))
    first = list(play(simulator, dispatcher, Diligent(), suite))
    simulator.restart(1, 7)  # nor does it matter what somebody else has done with it
    second = list(play(simulator, dispatcher, Diligent(), suite))
    assert [trace.scenario.episode for trace in second] == [0, 0, 0]
    assert list(map(told, second)) == list(map(told, first))


class Thinker(Restless):
    """It takes its time in the fourth step."""

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        time.sleep(0.01 if simulator.state.step[0] == 3 else 0.0)
        super().act(simulator, step, goals, actions)


def test_the_time_and_the_notes_of_the_controller_are_kept(drawn_maps: dict[str, WarehouseMap]) -> None:
    rules = Rules(robots=1, open_orders=1, episode_steps=10)
    traces = record(Game(rules, Batch(2), [drawn_maps["open"]], np.zeros((0, 2, 1), np.uint8)), Thinker)
    assert [dict(trace.notes) for trace in traces] == [{"warehouse": 0}, {"warehouse": 1}]
    for trace in traces:
        assert trace.decision_ms.shape == (10,)
        assert (trace.decision_ms > 0).all()
        assert trace.decision_ms[3] >= 10


@pytest.mark.parametrize(
    "changes",
    [{"seed": 1}, {"demand_seed": 1}, {"rules": Rules(robots=2, open_orders=1)}, {"fingerprints": ("0" * 64,)}],
)
def test_a_simulator_of_another_suite_is_refused(
    changes: dict[str, object], drawn_maps: dict[str, WarehouseMap]
) -> None:
    rules = Rules(robots=1, open_orders=1)
    simulator, suite = open_game(Game(rules, Batch(), [drawn_maps["open"]], np.zeros((0, 1, 1), np.uint8)))
    other = Suite.model_validate(suite.model_dump() | changes)
    with pytest.raises(ValueError, match="'random'"):
        list(play(simulator, DISPATCHERS.build(Component(name="nearest")), Restless(), other))
