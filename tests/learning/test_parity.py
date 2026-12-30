"""The same numbers as TorchRL, a library that others have tested. Nothing else in the project imports it."""

import pytest
import torch

from swarmops.learning import mixers, returns

WHERE = "TorchRL is in the `parity` group, which `make setup` installs"
functional = pytest.importorskip("torchrl.objectives.value.functional", reason=WHERE)
modules = pytest.importorskip("torchrl.modules", reason=WHERE)
pytestmark = pytest.mark.usefixtures("double")


def test_the_advantage_is_that_of_torchrl() -> None:
    random = torch.Generator().manual_seed(0)
    shape = (3, 100, 16, 4)  # seeds, steps, warehouses and robots
    reward, value, following = (torch.randn(shape, generator=random) for _ in range(3))
    chance = torch.rand(shape, generator=random)
    ended, cut = chance < 0.03, (chance >= 0.03) & (chance < 0.06)
    assert ended.any()
    assert cut.any()
    ours = returns.advantage(reward, value, following, ended, cut, discount=0.99, gae_lambda=0.95)
    for theirs in (functional.generalized_advantage_estimate, functional.vec_generalized_advantage_estimate):
        advantage, _ = theirs(0.99, 0.95, value, following, reward, done=ended | cut, terminated=ended, time_dim=1)
        assert (ours - advantage).abs().max() < 1e-5


def test_the_mixtures_are_those_of_torchrl() -> None:
    random, robots, state = torch.Generator().manual_seed(0), 4, 20
    values, seen = torch.randn(64, robots, generator=random), torch.randn(64, state, generator=random)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        theirs = modules.QMixer(state_shape=(state,), mixing_embed_dim=32, n_agents=robots, device="cpu")
    # The same weights: those that their network writes for each state, one column of 32 per robot.
    weights = theirs.hyper_w_1(seen).view(64, robots, 32)
    ours = mixers.monotonic(
        values, weights, theirs.hyper_b_1(seen), theirs.hyper_w_final(seen), theirs.V(seen).squeeze(-1)
    )
    assert (ours - theirs(values.unsqueeze(-1), seen).view(64)).abs().max() < 1e-5
    summed = modules.VDNMixer(n_agents=robots, device="cpu")(values.unsqueeze(-1)).view(64)
    assert (mixers.total(values) - summed).abs().max() < 1e-5
