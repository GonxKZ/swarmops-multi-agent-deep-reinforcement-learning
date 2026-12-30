"""What every registered dispatcher has to do. A new one is tested by being there."""

from collections.abc import Iterator
from dataclasses import fields, replace
from itertools import product

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from pydantic import JsonValue
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.control import Dispatcher, Goals
from swarmops.contracts.grid import NONE, Cell, Task
from swarmops.contracts.simulation import Simulator, StepArrays
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS

EXAMPLES: dict[str, dict[str, JsonValue]] = {}  # options of a dispatcher that cannot be built without them

every_dispatcher = pytest.mark.parametrize("name", DISPATCHERS.names())
relaxed = settings(deadline=None, max_examples=50, suppress_health_check=[HealthCheck.too_slow])


def build(name: str) -> Dispatcher:
    return DISPATCHERS.build(Component(name=name, options=EXAMPLES.get(name, {})))


def start(game: Game, **batch: int) -> Simulator:
    simulator = SIMULATORS.build(Component(name="reference"))(game.rules, replace(game.batch, **batch), game.maps)
    simulator.reset(StepArrays())
    return simulator


def noisy(goals: Goals) -> Goals:
    """Memory with something in it: a dispatcher writes every value and reads none."""
    return Goals(**{field.name: np.full_like(getattr(goals, field.name), 77) for field in fields(goals)})


def same(some: Goals, others: Goals) -> bool:
    return all(np.array_equal(getattr(some, field.name), getattr(others, field.name)) for field in fields(some))


def play(name: str, game: Game) -> Iterator[tuple[Simulator, Dispatcher, Goals]]:
    """Every step of the game, the last one included, with the goals of the dispatcher."""
    simulator, dispatcher = start(game), build(name)
    dispatcher.reset(simulator)
    goals = Goals.allocate(game.batch.envs, game.rules.robots)
    for actions in [*game.actions, None]:
        dispatcher.assign(simulator, goals)
        yield simulator, dispatcher, goals
        if actions is not None:
            simulator.step(actions, StepArrays())


@every_dispatcher
@relaxed
@given(game=games(maps=2, envs=2))
def test_every_goal_makes_sense(name: str, game: Game) -> None:
    for simulator, _, goals in play(name, game):
        state = simulator.state
        for env, robot in product(range(2), range(game.rules.robots)):
            floor = game.maps[(game.batch.first_env + env) % len(game.maps)]
            load, task, shelf = int(state.loads[env, robot]), Task(goals.task[env, robot]), int(goals.shelf[env, robot])
            if task == Task.IDLE:
                assert (goals.cell[env, robot], goals.remaining[env, robot]) == (NONE, 0)
                continue
            goal = simulator.layout.position(int(goals.cell[env, robot]))
            asked = simulator.orders(env)[:, 0].tolist()
            stands = [cell for s, cell in enumerate(state.shelf_cells[env].tolist()) if s not in state.loads[env]]
            if task == Task.CHARGE:
                assert floor.flags[goal] == Cell.CHARGER
            elif load == NONE:
                assert task == Task.FETCH
                assert shelf in asked
                assert shelf not in state.loads[env]
                assert goals.cell[env, robot] == state.shelf_cells[env, shelf]
            else:
                assert shelf == load  # it keeps the order that it has
                assert task == (Task.DELIVER if load in asked else Task.STOW)
                assert floor.flags[goal] == (Cell.STATION if task == Task.DELIVER else Cell.STORAGE)
                assert goals.cell[env, robot] not in stands


@every_dispatcher
@relaxed
@given(game=games())
def test_two_robots_never_go_for_the_same_thing(name: str, game: Game) -> None:
    for _, _, goals in play(name, game):
        for task in (Task.FETCH, Task.STOW, Task.CHARGE):
            cells = goals.cell[goals.task == task]
            assert len(np.unique(cells)) == len(cells), task.name


@every_dispatcher
@relaxed
@given(game=games())
def test_what_remains_is_the_shortest_way(name: str, game: Game) -> None:
    lift, floor = game.rules.lift_steps, game.maps[0]
    for simulator, _, goals in play(name, game):
        state, position = simulator.state, simulator.layout.position
        for robot, task in enumerate(goals.task[0].tolist()):
            if task == Task.IDLE:
                continue
            goal, loaded = int(goals.cell[0, robot]), state.loads[0, robot] != NONE
            here = (*position(int(state.cells[0, robot])), int(state.headings[0, robot]))
            steps = int(simulator.distances(goal, loaded=bool(loaded))[here])
            assert steps != NONE  # nobody is sent where it cannot arrive
            if task == Task.FETCH:
                stations = [simulator.layout.cell(*map(int, cell)) for cell in np.argwhere(floor.flags == Cell.STATION)]
                ways = [simulator.distances(station, loaded=True)[position(goal)].min() for station in stations]
                steps += lift + int(min(ways))
            elif task == Task.STOW:
                steps += lift
            assert goals.remaining[0, robot] == steps


@every_dispatcher
@relaxed
@given(game=games(maps=2, envs=3))
def test_asked_twice_it_answers_the_same(name: str, game: Game) -> None:
    for simulator, dispatcher, goals in play(name, game):
        again = noisy(goals)
        dispatcher.assign(simulator, again)
        assert same(again, goals)


@every_dispatcher
@relaxed
@given(game=games(maps=3, envs=3))
def test_goals_do_not_depend_on_the_batch(name: str, game: Game) -> None:
    """A warehouse on its own, with its own map: the numbers of the cells may change, but not the cells."""

    def alone(env: int) -> Iterator[tuple[Simulator, Dispatcher, Goals]]:
        number = game.batch.first_env + env
        batch = replace(game.batch, envs=1, first_env=number)
        return play(name, Game(game.rules, batch, [game.maps[number % len(game.maps)]], game.actions[:, env : env + 1]))

    def told(simulator: Simulator, goals: Goals, env: int) -> list[object]:
        cells = [None if cell == NONE else simulator.layout.position(cell) for cell in goals.cell[env].tolist()]
        return [cells, goals.task[env].tolist(), goals.shelf[env].tolist(), goals.remaining[env].tolist()]

    for (simulator, _, goals), *singles in zip(play(name, game), alone(0), alone(1), alone(2), strict=True):
        for env, (single, _, its_goals) in enumerate(singles):
            assert told(single, its_goals, 0) == told(simulator, goals, env)


@every_dispatcher
@relaxed
@given(game=games(maps=2, envs=2))
def test_another_one_goes_on_with_what_it_remembers(name: str, game: Game) -> None:
    """That is how a training run goes on after it was stopped: without a new `reset`."""
    other = build(name)
    for t, (simulator, dispatcher, goals) in enumerate(play(name, game)):
        if t == len(game.actions) // 2:
            other = build(name)
            other.load_state_dict({key: value.copy() for key, value in dispatcher.state_dict().items()})
        if t >= len(game.actions) // 2:
            again = noisy(goals)
            other.assign(simulator, again)
            assert same(again, goals)
