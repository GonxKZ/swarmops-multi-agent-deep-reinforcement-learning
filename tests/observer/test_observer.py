"""What a policy receives, and above all what it does not."""

from typing import Any, Literal

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from staging import look, rearrange
from strategies import Game, anywhere, games, words

from swarmops import _core
from swarmops.contracts.config import Component
from swarmops.contracts.control import BODY, ROUTE, Goals, Observation, ObservationSpec
from swarmops.contracts.grid import NONE, Action, Cell, Counter, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator, StepArrays
from swarmops.guide import Guide
from swarmops.observer import Observer
from swarmops.simulators import SIMULATORS


def start(game: Game) -> tuple[Simulator, StepArrays]:
    simulator = SIMULATORS.build(Component(name="reference"))(game.rules, game.batch, game.maps)
    step = StepArrays.allocate(game.batch.envs, game.rules.robots, game.rules.sensor_range)
    simulator.reset(step)
    return simulator, step


def observe(simulator: Simulator, spec: ObservationSpec, goals: Goals | None = None) -> Observation:
    shape = (simulator.batch.envs, simulator.rules.robots)
    step, observer = StepArrays.allocate(*shape, simulator.rules.sensor_range), Observer(simulator, spec)
    look(simulator, step)
    observation = observer.attach(step)
    observer.complete(goals or Goals.allocate(*shape), observation)
    return observation


@pytest.mark.parametrize("level", [1, 2])
@settings(deadline=None, max_examples=200)
@given(game=games(marks="..XXXX#G"), noise=words, dropout=st.sampled_from([0.0, 0.7]))
def test_what_a_robot_does_not_see_does_not_exist_for_it(
    level: Literal[1, 2], game: Game, noise: int, dropout: float
) -> None:
    """Move all that can be moved out of its window and where its sensor has failed, orders included: the robot still
    receives the same. At level 2 that has its goal, which does not change here, and at level 1 nothing of it."""
    simulator, step = start(game._replace(rules=game.rules.model_copy(update={"sensor_dropout": dropout})))
    random = np.random.default_rng(noise)
    for actions in game.actions[: random.integers(0, len(game.actions))]:
        simulator.step(actions, step)
    layout, state, reach = simulator.layout, simulator.state, game.rules.sensor_range
    # Whoever has a shelf underneath lifts it, because the shelves only get in the way of the robots that carry one.
    simulator.step(np.where(state.loads == NONE, Action.TOGGLE, Action.WAIT).astype(np.uint8), step)
    loaded = np.flatnonzero(state.loads[0] != NONE).tolist()
    me = int(random.choice(loaded if loaded and random.random() < 0.8 else game.rules.robots))
    row, column = layout.position(int(state.cells[0, me]))
    down, right = [(-1, 0), (0, 1), (1, 0), (0, -1)][int(state.headings[0, me])]
    assert step.window is not None
    sight = {
        (row + i - reach, column + j - reach)
        for (i, j), code in np.ndenumerate(step.window[0, me])
        if code != Cell.UNSEEN
    }
    free = [(int(r), int(c)) for r, c in np.argwhere(game.maps[0].flags != Cell.WALL)]
    hidden = [cell for cell in free if cell not in sight]
    # Its useful actions tell a robot with a shelf whether there is another one ahead, also where the sensor fails.
    known = {(row + down, column + right)} if me in loaded else set[tuple[int, int]]()

    def stir(state: dict[str, Any]) -> None:
        robots, shelves, orders = state["robots"], state["shelves"], state["orders"]
        carried = {robot["load"] for robot in robots}
        stores = [cell for cell in hidden if game.maps[0].flags[cell] == Cell.STORAGE and cell not in known]
        loose = [s for s, cell in enumerate(shelves) if tuple(cell) in stores and s not in carried]
        for s, k in zip(loose, random.permutation(len(stores)), strict=False):
            shelves[s] = stores[k]
        places = [hidden[int(k)] for k in random.permutation(len(hidden))]
        away = [robot for robot in robots if tuple(robot["cell"]) in hidden]
        for robot in sorted(away, key=lambda robot: robot["load"] is None):
            # A loaded robot cannot be over another shelf. They choose first, so that there is a place for each.
            taken = [] if robot["load"] is None else [tuple(c) for s, c in enumerate(shelves) if s not in carried]
            place = next(place for place in places if place not in taken)
            places.remove(place)
            robot["cell"] = place
            robot["heading"] = int(random.integers(4))
            robot["energy"] = int(random.integers(game.rules.energy.capacity + 1))
            robot["totals"][Counter.ENERGY_SPENT :] = [game.rules.energy.capacity - robot["energy"], 0]
            robot["busy"] = 0
            if robot["load"] is not None:
                shelves[robot["load"]] = robot["cell"]
        asked = [s for s, cell in enumerate(shelves) if tuple(cell) in hidden]
        lists = [orders[s] for s in asked]
        for s, k in zip(asked, random.permutation(len(asked)), strict=True):
            orders[s] = lists[k]

    spec, goals = ObservationSpec(level=level, sensor_range=reach), Goals.allocate(1, game.rules.robots)
    goals.task[:], goals.cell[:], goals.remaining[:] = Task.FETCH, layout.cell(*anywhere(game.maps[0], random)), 40
    before, digest = observe(simulator, spec, goals if level > 1 else None), simulator.digest(0)
    rearrange(simulator, 0, stir)
    assume(simulator.digest(0) != digest)
    after = observe(simulator, spec, goals)
    for name in ("window", "allowed", "body", "marks", *(["route"] if level > 1 else [])):
        np.testing.assert_array_equal(getattr(after, name)[0, me], getattr(before, name)[0, me], err_msg=name)
    assert (after.route is None) == (level == 1)
    assert after.position is None


def visible(simulator: Simulator, window: NDArray[np.uint16], shown: NDArray[np.uint8]) -> NDArray[np.int64]:
    """By definition: whoever stands in each visible cell, unless the sensor has failed there."""
    marks, reach = np.zeros(window.shape, np.int64), simulator.rules.sensor_range
    for (env, robot, i, j), code in np.ndenumerate(window):
        if code & Cell.ROBOT:
            cell = int(simulator.state.cells[env, robot]) + (i - reach) * simulator.layout.stride + (j - reach)
            marks[env, robot, i, j] = shown[env, simulator.state.cells[env].tolist().index(cell)]
    return marks


@settings(deadline=None)
@given(game=games(maps=2, envs=3), simulator_name=st.sampled_from(["reference", "ghost"]))
def test_every_field_is_what_the_contract_says(game: Game, simulator_name: str) -> None:
    simulator = SIMULATORS.build(Component(name=simulator_name))(game.rules, game.batch, game.maps)
    step = StepArrays.allocate(3, game.rules.robots, game.rules.sensor_range)
    simulator.reset(step)
    simulator.reset(step)  # episode 1
    observer = Observer(simulator, ObservationSpec(level=3, sensor_range=game.rules.sensor_range))
    observation, goals = observer.attach(step), Goals.allocate(3, game.rules.robots)
    state, layout = simulator.state, simulator.layout
    env = np.arange(game.batch.first_env, game.batch.first_env + 3, dtype=np.uint64)
    shown = _core.marks(game.batch.seed, env, np.ones(3, np.uint64), game.rules.robots)
    for actions in game.actions:
        goals.cell[:] = state.shelf_cells[:, :1]
        observer.complete(goals, observation)
        assert observation.body.shape[-1] == len(BODY)
        heading, loaded, energy, busy = np.moveaxis(observation.body, -1, 0)
        np.testing.assert_array_equal(heading, state.headings)
        np.testing.assert_array_equal(loaded, state.loads != NONE)
        np.testing.assert_array_equal(busy, state.busy)
        full = game.rules.energy.capacity
        np.testing.assert_array_equal(energy, state.energy * 255 // full if full else 255)
        np.testing.assert_array_equal(observation.marks, visible(simulator, observation.window, shown))
        assert observation.position is not None
        assert observation.route is not None
        for (e, a), cell in np.ndenumerate(state.cells):
            assert tuple(observation.position[e, a]) == layout.position(int(cell))
        route = np.empty_like(observation.route)
        Guide(simulator).write(goals, observation.window != Cell.UNSEEN, route)
        np.testing.assert_array_equal(observation.route, route)
        simulator.step(actions, step)


def small_game(floor: WarehouseMap, **rules: Any) -> Game:
    return Game(Rules(robots=4, open_orders=2, **rules), Batch(envs=2), [floor], np.zeros((1, 2, 4), np.uint8))


def test_what_the_simulator_writes_is_shared_and_not_copied(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator, step = start(small_game(drawn_maps["open"]))
    observer = Observer(simulator, ObservationSpec())
    observation = observer.attach(step)
    assert observation.window is step.window
    assert observation.allowed is step.allowed
    with pytest.raises(ValueError, match="window"):
        observer.attach(StepArrays(allowed=step.allowed))


def test_each_level_gets_what_it_is_owed(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator, _ = start(small_game(drawn_maps["open"]))
    fields = {
        (spec.level, spec.coordinates): (observation.route is not None, observation.position is not None)
        for spec in [
            ObservationSpec(level=level, coordinates=c) for level in (1, 2, 3) for c in ("relative", "absolute")
        ]
        for observation in [observe(simulator, spec)]
    }
    assert fields == {
        (1, "relative"): (False, False),
        (1, "absolute"): (False, True),
        (2, "relative"): (True, False),
        (2, "absolute"): (True, True),
        (3, "relative"): (True, True),
        (3, "absolute"): (True, True),
    }
    observer = Observer(simulator, ObservationSpec(level=2))
    bare = Observer(simulator, ObservationSpec(level=1)).attach(StepArrays.allocate(2, 4, 1))
    with pytest.raises(ValueError, match="route"):
        observer.complete(Goals.allocate(2, 4), bare)
    assert len(ROUTE) == 4


def test_marks_last_one_episode_and_numbers_for_ever(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator, step = start(small_game(drawn_maps["open"], sensor_range=9))  # everybody sees everybody
    drawn, fixed = [
        Observer(simulator, ObservationSpec(level=1, sensor_range=9, identity=identity))
        for identity in ("mark", "index")
    ]
    seen: list[set[int]] = []
    for _ in range(3):
        for observer, names in ((drawn, None), (fixed, {1, 2, 3, 4})):
            observation = observer.attach(step)
            observer.complete(Goals.allocate(2, 4), observation)
            shown = [set(marks[marks > 0].tolist()) for marks in observation.marks[0]]
            assert all(len(marks) == 4 and marks == shown[0] for marks in shown)
            if names is None:
                seen.append(shown[0])
            else:
                assert shown[0] == names
        simulator.reset(step)
    assert len({frozenset(marks) for marks in seen}) == 3


def test_a_large_battery_does_not_overflow(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator, _ = start(small_game(drawn_maps["open"], energy=Energy(capacity=10**9)))
    assert (observe(simulator, ObservationSpec(level=1)).body[..., 2] == 255).all()


def test_a_policy_keeps_the_sensor_that_it_was_trained_with(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator, _ = start(small_game(drawn_maps["open"], sensor_range=2))
    with pytest.raises(ValueError, match="sensor"):
        Observer(simulator, ObservationSpec(sensor_range=1))
