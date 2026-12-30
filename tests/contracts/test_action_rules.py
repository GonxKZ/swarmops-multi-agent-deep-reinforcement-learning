"""What every registered action rule has to do. A new one is tested by being there."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from strategies import Game, games

from swarmops.action_rules import ACTION_RULES
from swarmops.contracts.config import Component
from swarmops.contracts.control import ActionRule, Level
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.simulators import SIMULATORS

every_rule = pytest.mark.parametrize("name", ACTION_RULES.names())
relaxed = settings(deadline=None, max_examples=40, suppress_health_check=[HealthCheck.too_slow])


def build(name: str) -> ActionRule:
    return ACTION_RULES.build(Component(name=name))


class Performance:
    """An action rule behind a policy that wants anything, as long as it may be of some use."""

    def __init__(self, name: str, rules: Rules, batch: Batch, maps: list[WarehouseMap]) -> None:
        self.simulator = SIMULATORS.build(Component(name="reference"))(rules, batch, maps)
        self.rule, self.step = build(name), StepArrays.allocate(batch.envs, rules.robots, rules.sensor_range)
        self.reset()

    def reset(self, mask: NDArray[np.bool_] | None = None) -> None:
        self.simulator.reset(self.step, mask)
        self.rule.reset(self.simulator, mask)

    def scores(self) -> NDArray[np.float32]:
        """[E, A, 5]: those of a warehouse depend on its number and on its step, and not on the batch."""
        assert self.step.allowed is not None
        allowed = (self.step.allowed[..., None] >> np.arange(5)) & 1 == 1
        first, state = self.simulator.batch.first_env, self.simulator.state
        noise = [
            np.random.default_rng([first + env, int(state.episode[env]), int(state.step[env])]).normal(
                0, 2, (robots, 5)
            )
            for env, robots in enumerate(state.cells.shape[1:] * len(state.cells))
        ]
        logits = np.where(allowed, np.stack(noise), -np.inf)
        return (logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)).astype(np.float32)

    def choose(self, rule: ActionRule | None = None) -> NDArray[np.uint8]:
        """The actions of this step, written where there was something else."""
        actions = np.full(self.simulator.state.cells.shape, 77, np.uint8)
        (rule or self.rule).choose(self.simulator, self.scores(), actions)
        return actions

    def play(self, steps: int) -> Iterator[NDArray[np.uint8]]:
        for _ in range(steps):
            actions = self.choose()
            yield actions
            self.simulator.step(actions, self.step)


@every_rule
@relaxed
@given(game=games(maps=2, envs=2))
def test_it_only_chooses_what_the_policy_allows(name: str, game: Game) -> None:
    show = Performance(name, game.rules, game.batch, game.maps)
    for actions in show.play(game.rules.episode_steps):
        assert (np.take_along_axis(show.scores(), actions[..., None].astype(np.int64), axis=-1) > -np.inf).all()


@every_rule
@relaxed
@given(game=games(maps=2, envs=2))
def test_it_looks_but_does_not_touch(name: str, game: Game) -> None:
    show = Performance(name, game.rules, game.batch, game.maps)
    for _ in range(game.rules.episode_steps):
        scores, before = show.scores(), [show.simulator.digest(env) for env in range(game.batch.envs)]
        lent = scores.copy()
        actions, again = np.zeros(scores.shape[:2], np.uint8), np.zeros(scores.shape[:2], np.uint8)
        show.rule.choose(show.simulator, lent, actions)
        show.rule.choose(show.simulator, lent, again)
        np.testing.assert_array_equal(again, actions)  # to ask twice in the same step gives the same
        np.testing.assert_array_equal(lent, scores)
        assert [show.simulator.digest(env) for env in range(game.batch.envs)] == before
        show.simulator.step(actions, show.step)


@every_rule
@relaxed
@given(game=games(maps=3, envs=3))
def test_a_warehouse_does_not_depend_on_its_batch(name: str, game: Game) -> None:
    def alone(env: int) -> Performance:
        number = game.batch.first_env + env
        floor = game.maps[number % len(game.maps)]
        return Performance(name, game.rules, replace(game.batch, envs=1, first_env=number), [floor])

    steps = game.rules.episode_steps
    whole = Performance(name, game.rules, game.batch, game.maps).play(steps)
    for together, *apart in zip(whole, *(alone(env).play(steps) for env in range(3)), strict=True):
        np.testing.assert_array_equal(together, np.concatenate(apart))


@every_rule
@relaxed
@given(game=games(maps=2, envs=2), which=st.integers(0, 1))
def test_a_new_episode_starts_from_nothing(name: str, game: Game, which: int) -> None:
    """In the warehouse that starts again, and only in that one."""
    left, half = game.rules.episode_steps // 2, (game.rules.episode_steps + 1) // 2
    show, undisturbed = (Performance(name, game.rules, game.batch, game.maps) for _ in range(2))
    for some, others in zip(show.play(half), undisturbed.play(half), strict=True):
        np.testing.assert_array_equal(some, others)
    show.reset(np.arange(2) == which)
    newcomer = build(name)
    newcomer.reset(show.simulator)
    for _, same in zip(range(left), undisturbed.play(left), strict=True):
        fresh, actions = show.choose(newcomer), show.choose()
        np.testing.assert_array_equal(actions[which], fresh[which])
        np.testing.assert_array_equal(actions[1 - which], same[1 - which])
        show.simulator.step(actions, show.step)


@every_rule
def test_it_says_what_it_looks_at(name: str) -> None:
    assert build(name).level in Level
