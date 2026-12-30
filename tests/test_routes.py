"""The tables that the guide, the dispatchers and the planners share."""

from itertools import product

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import Game, anywhere, games, words

from swarmops.contracts.config import Component
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.routes import Routes
from swarmops.simulators import SIMULATORS


@settings(deadline=None)
@given(game=games(maps=3, envs=3), noise=words, turns=st.booleans())
def test_they_are_the_distances_of_the_simulator(game: Game, noise: int, *, turns: bool) -> None:
    """Of every robot to the goal of every other one of its warehouse, and to its own."""
    simulator = SIMULATORS.build(Component(name="reference"))(game.rules, game.batch, game.maps)
    simulator.reset(StepArrays())
    layout, cells, headings = simulator.layout, simulator.state.cells, simulator.state.headings
    routes, random = Routes(simulator, turns=turns), np.random.default_rng(noise)
    for _ in range(2):  # the second time, some of the tables are already there
        goals = np.full(cells.shape, NONE, np.uint16)
        loaded = random.random(goals.shape) < 0.5
        expected = np.full((*goals.shape, goals.shape[1]), NONE, np.uint16)
        for env, robot in product(range(3), range(game.rules.robots)):
            if random.random() < 0.8:
                index = (game.batch.first_env + env) % len(game.maps)
                goal = layout.cell(*anywhere(game.maps[index], random))
                table = simulator.distances(goal, loaded=bool(loaded[env, robot]), map_index=index, turns=turns)
                goals[env, robot] = goal
                expected[env, :, robot] = [
                    table[*layout.position(cell), heading]
                    for cell, heading in zip(cells[env].tolist(), headings[env].tolist(), strict=True)
                ]
        found = routes.steps(goals[:, None], loaded[:, None], cells[..., None], headings[..., None])
        assert found.dtype == np.uint16
        np.testing.assert_array_equal(found, expected)
        own = routes.steps(goals, loaded, cells, headings)
        np.testing.assert_array_equal(own, np.diagonal(expected, axis1=1, axis2=2))


def test_a_new_table_does_not_copy_the_others(drawn_maps: dict[str, WarehouseMap]) -> None:
    """One goal after another, every cell of a map. The tables only move when there is no room for the next one."""
    rules = Rules(robots=1, open_orders=1, arrivals_per_step=0.0)
    simulator = SIMULATORS.build(Component(name="reference"))(rules, Batch(), [drawn_maps["open"]])
    simulator.reset(StepArrays())
    routes, state, loaded = Routes(simulator), simulator.state, np.zeros((1, 1), np.bool_)
    goals = [np.array([[simulator.layout.cell(row, column)]], np.uint16) for row, column in np.ndindex(5, 10)]
    rooms, answers = list[object](), list[int]()
    for goal in goals:
        answers.append(routes.steps(goal, loaded, state.cells, state.headings).item())
        rooms.append(routes._tables)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert len({id(room) for room in rooms}) <= 7  # 1, 2, 4... 64
    assert [routes.steps(goal, loaded, state.cells, state.headings).item() for goal in goals] == answers


def test_there_is_no_way_from_out_of_a_map(drawn_maps: dict[str, WarehouseMap]) -> None:
    """Neither from the border nor from the cells that the first map lacks because the other one is larger."""
    rules = Rules(robots=1, open_orders=1, arrivals_per_step=0.0)
    maps = [drawn_maps["walls"], drawn_maps["open"]]  # 4x5 and 5x10
    simulator = SIMULATORS.build(Component(name="reference"))(rules, Batch(envs=2), maps)
    simulator.reset(StepArrays())
    layout, loaded = simulator.layout, np.zeros((2, 1), np.bool_)
    goals = np.full((2, 1), layout.cell(0, 0), np.uint16)
    everywhere = np.arange(layout.stride * (layout.height + 2 * layout.border))[None]
    steps = Routes(simulator).steps(goals, loaded, everywhere, np.zeros((1, 1), np.int64))
    for floor, found in zip(maps, steps, strict=True):
        inside = {layout.cell(int(row), int(column)) for row, column in np.argwhere(floor.flags != Cell.WALL)}
        assert {cell for cell, left in enumerate(found.tolist()) if left != NONE} <= inside


def test_a_goal_out_of_its_map_is_an_error(drawn_maps: dict[str, WarehouseMap]) -> None:
    rules = Rules(robots=1, open_orders=1, arrivals_per_step=0.0)
    maps = [drawn_maps["walls"], drawn_maps["open"]]  # 4x5 and 5x10
    simulator = SIMULATORS.build(Component(name="reference"))(rules, Batch(envs=2), maps)
    simulator.reset(StepArrays())
    routes, state = Routes(simulator), simulator.state
    goals = np.array([[NONE], [simulator.layout.cell(4, 9)]], np.uint16)
    assert routes.steps(goals, np.zeros((2, 1), np.bool_), state.cells, state.headings)[1, 0] != NONE
    with pytest.raises(ValueError, match="outside the map"):
        routes.steps(goals[::-1], np.zeros((2, 1), np.bool_), state.cells, state.headings)
