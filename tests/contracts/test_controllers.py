"""What every registered controller has to do. A new one is tested by being there."""

from collections.abc import Iterator
from dataclasses import fields, replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from pydantic import JsonValue
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Goals, Level, Weights
from swarmops.contracts.grid import Action, Counter
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.simulators import SIMULATORS

EXAMPLES: dict[str, dict[str, JsonValue]] = {}  # options of a controller that cannot be built without them

every_controller = pytest.mark.parametrize("name", CONTROLLERS.names())
relaxed = settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.too_slow])


def build(name: str) -> Controller:
    return CONTROLLERS.build(Component(name=name, options=EXAMPLES.get(name, {})))


class Match:
    """A controller in a warehouse, with a dispatcher that is always the same one."""

    def __init__(self, name: str, rules: Rules, batch: Batch, maps: list[WarehouseMap]) -> None:
        self.simulator: Simulator = SIMULATORS.build(Component(name="reference"))(rules, batch, maps)
        self.dispatcher, self.controller = DISPATCHERS.build(Component(name="nearest")), build(name)
        self.step = StepArrays.allocate(batch.envs, rules.robots, rules.sensor_range)
        self.goals = Goals.allocate(batch.envs, rules.robots)
        self.reset()

    def reset(self, mask: NDArray[np.bool_] | None = None) -> None:
        self.simulator.reset(self.step, mask)
        self.dispatcher.reset(self.simulator, mask)
        self.controller.reset(self.simulator, mask)

    def decide(self, controller: Controller | None = None) -> NDArray[np.uint8]:
        """The actions of this step, written where there was something else."""
        self.dispatcher.assign(self.simulator, self.goals)
        actions = np.full(self.goals.cell.shape, 77, np.uint8)
        (controller or self.controller).act(self.simulator, self.step, self.goals, actions)
        return actions

    def play(self, steps: int) -> Iterator[NDArray[np.uint8]]:
        for _ in range(steps):
            actions = self.decide()
            yield actions
            self.simulator.step(actions, self.step)


@every_controller
@relaxed
@given(game=games(maps=2, envs=2))
def test_every_robot_gets_an_action(name: str, game: Game) -> None:
    for actions in Match(name, game.rules, game.batch, game.maps).play(game.rules.episode_steps):
        assert (actions < len(Action)).all()


@every_controller
@relaxed
@given(game=games(maps=2, envs=2))
def test_it_looks_but_does_not_touch(name: str, game: Game) -> None:
    match = Match(name, game.rules, game.batch, game.maps)
    for _ in range(game.rules.episode_steps):
        actions = match.decide()

        def everything() -> list[object]:
            arrays = [getattr(table, field.name) for table in (match.goals, match.step) for field in fields(table)]
            digests = [match.simulator.digest(env) for env in range(game.batch.envs)]
            return [*digests, *(None if array is None else array.tobytes() for array in arrays)]

        before = everything()
        match.controller.act(match.simulator, match.step, match.goals, np.zeros_like(actions))
        assert everything() == before
        match.simulator.step(actions, match.step)


@every_controller
@relaxed
@given(game=games(maps=3, envs=3))
def test_a_warehouse_does_not_depend_on_its_batch(name: str, game: Game) -> None:
    def alone(env: int) -> Match:
        number = game.batch.first_env + env
        floor = game.maps[number % len(game.maps)]
        return Match(name, game.rules, replace(game.batch, envs=1, first_env=number), [floor])

    steps = game.rules.episode_steps
    whole = Match(name, game.rules, game.batch, game.maps).play(steps)
    for together, *apart in zip(whole, *(alone(env).play(steps) for env in range(3)), strict=True):
        np.testing.assert_array_equal(together, np.concatenate(apart))


@every_controller
@relaxed
@given(game=games(maps=2, envs=2), which=st.integers(0, 1))
def test_a_new_episode_starts_from_nothing(name: str, game: Game, which: int) -> None:
    """In the warehouse that starts again, and only in that one."""
    left, half = game.rules.episode_steps // 2, (game.rules.episode_steps + 1) // 2
    match, undisturbed = (Match(name, game.rules, game.batch, game.maps) for _ in range(2))
    for some, others in zip(match.play(half), undisturbed.play(half), strict=True):
        np.testing.assert_array_equal(some, others)
    match.reset(np.arange(2) == which)
    newcomer = build(name)
    newcomer.reset(match.simulator)
    for _, same in zip(range(left), undisturbed.play(left), strict=True):
        fresh, actions = match.decide(newcomer), match.decide()
        np.testing.assert_array_equal(actions[which], fresh[which])
        np.testing.assert_array_equal(actions[1 - which], same[1 - which])
        match.simulator.step(actions, match.step)


@every_controller
def test_it_says_what_it_is(name: str, drawn_maps: dict[str, WarehouseMap]) -> None:
    match = Match(name, Rules(robots=2, open_orders=2, episode_steps=30), Batch(), [drawn_maps["open"]])
    assert len(list(match.play(30))) == 30
    assert match.controller.level in Level
    assert match.controller.weights is None or isinstance(match.controller.weights, Weights)
    assert all(isinstance(key, str) and count >= 0 for key, count in match.controller.notes(0).items())


@every_controller
def test_a_planner_delivers(name: str, drawn_maps: dict[str, WarehouseMap]) -> None:
    """With nobody in the way. What a network does depends on its training, and is not measured here."""
    match = Match(name, Rules(robots=1, open_orders=1, episode_steps=300), Batch(envs=4), [drawn_maps["open"]])
    if match.controller.weights is not None:
        pytest.skip("it was trained")
    assert len(list(match.play(300))) == 300
    assert match.simulator.state.counters[..., Counter.DELIVERED].min() >= 10
