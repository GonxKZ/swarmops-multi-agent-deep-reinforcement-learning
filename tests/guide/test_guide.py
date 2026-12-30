"""What the guide tells each robot, against its definition: cell by cell, robot by robot."""

from itertools import product

import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray
from staging import rearrange
from strategies import Game, anywhere, games, words

from swarmops import _core
from swarmops.contracts.config import Component
from swarmops.contracts.control import ROUTE, Goals
from swarmops.contracts.grid import NONE, Cell, Heading, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.guide import Guide
from swarmops.simulators import SIMULATORS


def one_robot(
    floor: WarehouseMap, cell: tuple[int, int], heading: Heading, load: int | None = None, *, name: str = "reference"
) -> Simulator:
    rules = Rules(robots=1, open_orders=1, arrivals_per_step=0.0)
    simulator = SIMULATORS.build(Component(name=name))(rules, Batch(), [floor])
    simulator.reset(StepArrays())

    def place(state: dict[str, object]) -> None:
        robots, shelves = state["robots"], state["shelves"]
        assert isinstance(robots, list)
        assert isinstance(shelves, list)
        robots[0] |= {"cell": cell, "heading": heading, "load": load}
        if load is not None:
            shelves[load] = cell

    rearrange(simulator, 0, place)
    return simulator


def guide(simulator: Simulator, goals: Goals, seen: NDArray[np.bool_] | None = None) -> NDArray[np.int8]:
    """With a sensor that shows every cell, unless the test says otherwise."""
    side = 2 * simulator.rules.sensor_range + 1
    route = np.full((*goals.cell.shape, len(ROUTE) + side * side), 99, np.int8)
    Guide(simulator).write(goals, np.ones((*goals.cell.shape, side, side), np.bool_) if seen is None else seen, route)
    return route


NO = -128


@pytest.mark.parametrize(
    ("load", "cells"),
    [
        (None, [NO, 1, 2, NO, 0, 1, NO, -1, 0]),  # empty, it passes under the shelves
        (3, [NO, 1, NO, NO, 0, -1, NO, -1, -2]),  # loaded, it goes around them, and cannot enter the one at its side
    ],
)
def test_the_way_to_a_shelf(drawn_maps: dict[str, WarehouseMap], load: int | None, cells: list[int]) -> None:
    """From the left edge of the drawing to the first shelf: two cells up and one to the right."""
    simulator = one_robot(drawn_maps["open"], (3, 0), Heading.NORTH, load)
    goals = Goals.allocate(1, 1)
    goals.task[0], goals.cell[0], goals.remaining[0] = Task.FETCH, simulator.layout.cell(1, 1), 9
    assert guide(simulator, goals)[0, 0].tolist() == [Task.FETCH, 2, 1, 4, *cells]


def test_without_a_goal_there_are_only_the_cells_that_it_cannot_enter(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator = one_robot(drawn_maps["open"], (3, 0), Heading.EAST, load=3)
    assert guide(simulator, Goals.allocate(1, 1))[0, 0].tolist() == [0, 0, 0, 0, NO, 0, NO, NO, 0, 0, NO, 0, 0]


def test_a_shelf_that_the_sensor_has_missed_is_not_in_the_guide(drawn_maps: dict[str, WarehouseMap]) -> None:
    """There is one ahead, to the right. The wall on the other side does not depend on the sensor: it is in the map."""
    simulator = one_robot(drawn_maps["open"], (3, 0), Heading.NORTH, load=3)
    goals, seen = Goals.allocate(1, 1), np.ones((1, 1, 3, 3), np.bool_)
    goals.task[0], goals.cell[0], goals.remaining[0] = Task.FETCH, simulator.layout.cell(1, 1), 9
    assert guide(simulator, goals, seen)[0, 0, 4:].tolist() == [NO, 1, NO, NO, 0, -1, NO, -1, -2]
    seen[0, 0, 0] = False
    assert guide(simulator, goals, seen)[0, 0, 4:].tolist() == [NO, 1, 2, NO, 0, -1, NO, -1, -2]


def test_a_robot_can_always_stand_where_it_is() -> None:
    """Even with its shelf over another one on the floor. That only happens when robots go through each other."""
    floor = WarehouseMap.from_rows("small", ["XX", ".G"])
    simulator = one_robot(floor, (0, 0), Heading.NORTH, load=1, name="ghost")
    assert guide(simulator, Goals.allocate(1, 1))[0, 0].tolist() == [0, 0, 0, 0, NO, NO, NO, NO, 0, 0, NO, 0, 0]


def by_definition(simulator: Simulator, goals: Goals, seen: NDArray[np.bool_]) -> NDArray[np.int64]:
    state, layout, reach = simulator.state, simulator.layout, simulator.rules.sensor_range
    route = np.zeros((*goals.cell.shape, len(ROUTE) + (2 * reach + 1) ** 2), np.int64)
    for env, robot in product(range(simulator.batch.envs), range(simulator.rules.robots)):
        goal = int(goals.cell[env, robot])
        flags = simulator.maps[(simulator.batch.first_env + env) % len(simulator.maps)].flags
        loads, loaded = state.loads[env].tolist(), state.loads[env, robot] != NONE
        stands = [
            cell for shelf, cell in enumerate(state.shelf_cells[env].tolist()) if shelf not in loads and cell != NONE
        ]
        resting = {layout.position(cell) for cell in stands}
        row, column = layout.position(int(state.cells[env, robot]))
        left = np.zeros(flags.shape, np.int64)
        if goal != NONE:
            to = layout.position(goal)
            left = _core.distances(flags, to, loaded=bool(loaded), turns=False)[..., 0].astype(np.int64)
            down, right, heading = to[0] - row, to[1] - column, int(state.headings[env, robot])
            sides = [(-down, right), (right, down), (down, -right), (-right, -down)][heading]
            route[env, robot, :4] = goals.task[env, robot], *sides, min(int(goals.remaining[env, robot]) // 2, 127)
        for k, (i, j) in enumerate(product(range(-reach, reach + 1), repeat=2)):
            there = (row + i, column + j)
            enters = 0 <= there[0] < flags.shape[0] and 0 <= there[1] < flags.shape[1] and flags[there] != Cell.WALL
            shelf = there in resting and (i, j) != (0, 0) and seen[env, robot, i + reach, j + reach]
            if not enters or (loaded and shelf):
                route[env, robot, 4 + k] = NO
            else:
                route[env, robot, 4 + k] = min(max(left[row, column] - left[there], -127), 127)
    return route


@settings(deadline=None)
@given(game=games(maps=2, envs=3), noise=words)
def test_every_value_is_what_its_name_says(game: Game, noise: int) -> None:
    simulator = SIMULATORS.build(Component(name="reference"))(game.rules, game.batch, game.maps)
    simulator.reset(StepArrays())
    random, goals = np.random.default_rng(noise), Goals.allocate(3, game.rules.robots)
    for actions in game.actions:
        simulator.step(actions, StepArrays())
    for env, robot in product(range(3), range(game.rules.robots)):
        floor = game.maps[(game.batch.first_env + env) % len(game.maps)]
        if random.random() < 0.8:
            goals.cell[env, robot] = simulator.layout.cell(*anywhere(floor, random))
            goals.task[env, robot] = random.integers(1, 5)
            goals.remaining[env, robot] = random.choice([0, 7, 253, 254, 300, NONE])
    side = 2 * game.rules.sensor_range + 1
    seen = random.random((*goals.cell.shape, side, side)) < 0.7
    np.testing.assert_array_equal(guide(simulator, goals, seen), by_definition(simulator, goals, seen))
