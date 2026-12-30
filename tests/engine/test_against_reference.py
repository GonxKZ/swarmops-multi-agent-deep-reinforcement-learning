"""The engine and the reference play the same games. After every step they have to agree in all that can be seen."""

from dataclasses import fields
from typing import Any, Final

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.simulation import Batch, Energy, Simulator, StateView, StepArrays, Tie
from swarmops.simulators import SIMULATORS

STATE: Final = [name for name, value in vars(StateView).items() if isinstance(value, property)]

# What RWARE does not have, one at a time, with whatever else the game brings. The last one is everything together.
FORCED: Final[dict[str, dict[str, Any]]] = {
    "energy": {"energy": Energy(capacity=30, wait=1, charge=7)},
    "faults": {"fault_probability": 0.2, "fault_steps": 3},
    "a sensor that fails": {"sensor_dropout": 0.3},
    "orders that come by themselves": {"arrivals_per_step": 0.7},
    "service": {"service_steps": 2, "lift_steps": 3},
    "nobody follows": {"following": False},
    "ties that somebody settles": {"tie": Tie.GIVEN},
}
FORCED["all of them"] = {name: value for rules in FORCED.values() for name, value in rules.items()}


def build(name: str, game: Game, threads: int = 1) -> Simulator:
    batch = Batch(game.batch.envs, game.batch.first_env, game.batch.seed, game.batch.demand_seed, threads)
    return SIMULATORS.build(Component(name=name))(game.rules, batch, game.maps)


def assert_same(ours: Simulator, theirs: Simulator, out: StepArrays, wanted: StepArrays) -> None:
    for field in fields(StepArrays):
        np.testing.assert_array_equal(getattr(out, field.name), getattr(wanted, field.name), err_msg=field.name)
    for name in STATE:
        np.testing.assert_array_equal(getattr(ours.state, name), getattr(theirs.state, name), err_msg=name)
    for env in range(ours.batch.envs):
        assert ours.digest(env) == theirs.digest(env)
        assert ours.orders(env).tolist() == theirs.orders(env).tolist()


@pytest.mark.parametrize("rule", FORCED)
@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(game=games(maps=3, envs=3), threads=st.integers(1, 3), noise=st.integers(0, 2**32))
def test_every_step_is_that_of_the_reference(rule: str, game: Game, threads: int, noise: int) -> None:
    game = game._replace(rules=game.rules.model_copy(update=FORCED[rule]))
    ours, theirs = build("native", game, threads), build("reference", game)
    shape = (game.batch.envs, game.rules.robots)
    out, wanted = (StepArrays.allocate(*shape, game.rules.sensor_range, rware=True) for _ in range(2))
    ours.reset(out)
    theirs.reset(wanted)
    assert_same(ours, theirs, out, wanted)
    keys = np.random.default_rng(noise)
    for actions in game.actions:
        if game.rules.tie is Tie.GIVEN:  # with so few keys, some are equal, and then the number decides
            given_keys = keys.integers(0, 3, shape, np.uint32)
            ours.set_priority(given_keys)
            theirs.set_priority(given_keys)
        ours.step(actions, out)
        theirs.step(actions, wanted)
        assert_same(ours, theirs, out, wanted)
