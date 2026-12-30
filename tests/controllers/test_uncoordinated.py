"""Everyone goes its own way: the shortest one, whoever is in it."""

from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from staging import rearrange
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Dispatcher, Goals
from swarmops.contracts.grid import CANCELLED, NONE, Action, Cell, Event, Heading, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS

AHEAD = {Heading.NORTH: (-1, 0), Heading.EAST: (0, 1), Heading.SOUTH: (1, 0), Heading.WEST: (0, -1)}
STOPPED = Event.FAULT | Event.BUSY | Event.DEPLETED
relaxed = settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])
every_search = pytest.mark.parametrize("search", ["tables", "dijkstra", "astar"])


def build(search: str) -> Controller:
    return CONTROLLERS.build(Component(name="uncoordinated", options={"search": search}))


def team(
    rules: Rules, batch: Batch, maps: list[WarehouseMap], search: str = "tables"
) -> tuple[Simulator, Dispatcher, Controller]:
    simulator = SIMULATORS.build(Component(name="reference"))(rules, batch, maps)
    simulator.reset(StepArrays())
    dispatcher, controller = DISPATCHERS.build(Component(name="nearest")), build(search)
    dispatcher.reset(simulator)
    controller.reset(simulator)
    return simulator, dispatcher, controller


@every_search
@relaxed
@given(game=games(crowd=1))
def test_a_lone_robot_wastes_no_step(search: str, game: Game) -> None:
    simulator, dispatcher, controller = team(game.rules, game.batch, game.maps, search)
    out = StepArrays.allocate(1, 1, game.rules.sensor_range)
    assert out.events is not None
    before, after, actions = Goals.allocate(1, 1), Goals.allocate(1, 1), np.zeros((1, 1), np.uint8)
    for _ in range(game.rules.episode_steps):
        dispatcher.assign(simulator, before)
        arrived = simulator.state.cells[0, 0] == before.cell[0, 0]
        controller.act(simulator, out, before, actions)
        simulator.step(actions, out)
        dispatcher.assign(simulator, after)
        event, task = int(out.events[0, 0]), before.task[0, 0]
        if event & STOPPED or task == Task.IDLE:
            continue
        assert not event & (CANCELLED | Event.INVALID)
        if not arrived:
            assert event & (Event.MOVED | Event.TURNED)
            if (after.task[0, 0], after.cell[0, 0]) == (task, before.cell[0, 0]):
                assert after.remaining[0, 0] == before.remaining[0, 0] - 1
        elif task != Task.DELIVER:
            assert event & (Event.LIFTED | Event.STOWED)


@every_search
@relaxed
@given(game=games(maps=2, envs=2))
def test_nobody_changes_its_way_because_of_the_others(search: str, game: Game) -> None:
    """Each action leaves the robot one step nearer, had there been nobody else. It only turns if advancing does not."""
    simulator, dispatcher, controller = team(game.rules, game.batch, game.maps, search)
    goals, state, layout = Goals.allocate(2, game.rules.robots), simulator.state, simulator.layout
    actions = np.zeros((2, game.rules.robots), np.uint8)
    for noise in game.actions:
        dispatcher.assign(simulator, goals)
        controller.act(simulator, StepArrays(), goals, actions)
        for (env, robot), action in np.ndenumerate(actions):
            goal, heading = int(goals.cell[env, robot]), Heading(state.headings[env, robot])
            if goal == NONE:
                assert action == Action.WAIT
                continue
            index, loaded = (game.batch.first_env + env) % len(game.maps), bool(state.loads[env, robot] != NONE)
            ways = simulator.distances(goal, loaded=loaded, map_index=index)
            cell, (down, right) = int(state.cells[env, robot]), AHEAD[heading]
            row, column = layout.position(cell)
            now = int(ways[row, column, heading])
            turned = {turn: int(ways[row, column, (heading + turn) % 4]) for turn in (1, -1)}
            ahead = cell + down * layout.stride + right
            there = int(state.codes[env].flat[ahead])
            enters = not there & Cell.WALL and (not loaded or not there & Cell.STORAGE or ahead == goal)
            if now == 0:
                lifts = goals.task[env, robot] in (Task.FETCH, Task.STOW)
                assert action == (Action.TOGGLE if lifts else Action.WAIT)
            elif action == Action.FORWARD:
                assert enters
                assert ways[row + down, column + right, heading] == now - 1
            else:
                assert turned[{Action.RIGHT: 1, Action.LEFT: -1}[Action(action)]] == now - 1
                # A search from scratch may start with the turn when both are as good.
                assert search != "tables" or not enters or ways[row + down, column + right, heading] != now - 1
        simulator.step(noise, StepArrays())


@relaxed
@given(game=games(maps=2, envs=2))
def test_astar_opens_no_more_nodes_than_dijkstra(game: Game) -> None:
    """In every step and with the same robots to move: what they choose may differ, but neither way is longer."""
    simulator, dispatcher, blind = team(game.rules, game.batch, game.maps, "dijkstra")
    guided = build("astar")
    guided.reset(simulator)
    goals, actions = Goals.allocate(2, game.rules.robots), np.zeros((2, game.rules.robots), np.uint8)
    before = np.zeros((2, 2), np.int64)
    for noise in game.actions:
        dispatcher.assign(simulator, goals)
        for controller in (blind, guided):
            controller.act(simulator, StepArrays(), goals, actions)
        after = np.array(
            [[controller.notes(env)["opened_nodes"] for env in range(2)] for controller in (blind, guided)]
        )
        opened, before = after - before, after
        assert (opened[1] <= opened[0]).all()
        busy = (goals.cell != NONE) & (goals.cell != simulator.state.cells)
        np.testing.assert_array_equal(opened > 0, np.broadcast_to(busy.any(axis=1), (2, 2)))
        simulator.step(noise, StepArrays())


def test_two_robots_face_to_face_stay_there() -> None:
    """One brings a shelf to the station and the other one goes for the next, in an aisle for one."""
    floor = WarehouseMap.from_rows("aisle", ["......G", "X#####X"])
    simulator, dispatcher, controller = team(
        Rules(robots=2, open_orders=2, arrivals_per_step=0.0, episode_steps=60), Batch(), [floor]
    )

    def meet(state: dict[str, Any]) -> None:
        state |= {"orders": [[0], [0]], "created": 2, "shelves": [[1, 0], [0, 2]]}
        state["robots"][0] |= {"cell": [0, 2], "heading": Heading.EAST, "load": 1}
        state["robots"][1] |= {"cell": [0, 3], "heading": Heading.WEST}

    rearrange(simulator, 0, meet)
    goals, actions = Goals.allocate(1, 2), np.zeros((1, 2), np.uint8)
    for _ in range(60):
        dispatcher.assign(simulator, goals)
        controller.act(simulator, StepArrays(), goals, actions)
        assert goals.task.tolist() == [[Task.DELIVER, Task.FETCH]]
        assert actions.tolist() == [[Action.FORWARD, Action.FORWARD]]
        simulator.step(actions, StepArrays())
    assert [simulator.layout.position(cell) for cell in simulator.state.cells[0].tolist()] == [(0, 2), (0, 3)]
