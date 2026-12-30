"""The draw that every rule shares: the right frequencies, and the same numbers in any batch."""

from types import SimpleNamespace
from typing import cast

import numpy as np
from numpy.typing import NDArray

from swarmops.action_rules.gumbel import drawn
from swarmops.contracts.simulation import Batch, Simulator


def moment(batch: Batch, episode: int = 0, step: int = 0) -> Simulator:
    """All that a draw looks at of a simulator."""
    clock = {name: np.full(batch.envs, value, np.uint32) for name, value in (("episode", episode), ("step", step))}
    return cast("Simulator", SimpleNamespace(batch=batch, state=SimpleNamespace(**clock)))


def scores(envs: int, robots: int, probabilities: list[float]) -> NDArray[np.float32]:
    with np.errstate(divide="ignore"):
        return np.broadcast_to(np.log(np.array(probabilities, np.float32)), (envs, robots, 5))


def test_each_action_comes_out_as_often_as_the_policy_says() -> None:
    chances = [0.05, 0.6, 0.25, 0.1, 0.0]
    best = drawn(moment(Batch(envs=4000, seed=5)), scores(4000, 5, chances)).argmax(axis=-1)
    counts = np.bincount(best.ravel(), minlength=5)
    expected = 20_000 * np.array(chances)
    assert counts[4] == 0, "what is not allowed is never drawn"
    # Chi-square with three degrees of freedom. A fair draw goes over 16.27 once in a thousand seeds, and this is one.
    assert (((counts - expected) ** 2)[:4] / expected[:4]).sum() < 16.27


def test_what_comes_second_is_what_it_would_draw_without_the_first() -> None:
    chances = np.array([0.05, 0.6, 0.25, 0.1, 0.0])
    ranked = np.argsort(-drawn(moment(Batch(envs=4000, seed=5)), scores(4000, 5, chances.tolist())), axis=-1)
    second = ranked[ranked[..., 0] == 1][:, 1]  # those that drew action 1
    left = np.where(np.arange(5) == 1, 0, chances) / 0.4
    counts, expected = np.bincount(second, minlength=5), len(second) * left
    some = expected > 0
    assert counts[~some].sum() == 0
    assert ((counts - expected)[some] ** 2 / expected[some]).sum() < 13.82  # two degrees of freedom, one in a thousand


def test_the_noise_of_a_warehouse_does_not_depend_on_its_batch() -> None:
    flat = scores(6, 3, [0.2] * 5)
    whole = drawn(moment(Batch(envs=6, first_env=10, seed=2)), flat)
    alone = drawn(moment(Batch(envs=1, first_env=13, seed=2)), flat[:1])
    np.testing.assert_array_equal(alone[0], whole[3])


def test_every_decision_has_its_own_noise() -> None:
    batch, flat = Batch(envs=2, seed=2), scores(2, 3, [0.2] * 5)
    noises = [drawn(moment(batch, episode, step), flat) for episode in (0, 1) for step in (0, 1)]
    noises.append(drawn(moment(Batch(envs=2, seed=3)), flat))
    values = np.stack(noises)
    assert np.isfinite(values).all()
    assert len(np.unique(values)) == values.size
