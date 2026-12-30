"""Layers with the weights of many runs in one tensor: each run has to get what it would get on its own."""

import pytest
import torch
from learning.scenes import plain
from torch import Tensor, nn

from swarmops.learning.networks import GRU, Dense, Listener, initialise

pytestmark = pytest.mark.usefixtures("double")

SEEDS, STEPS, ENVS, ROBOTS = 3, 7, 2, 4


def generators(*seeds: int) -> list[torch.Generator]:
    return [torch.Generator().manual_seed(seed) for seed in seeds]


def noise(*shape: int) -> Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(1))


def test_every_run_multiplies_by_its_own_weights() -> None:
    layer, x = Dense(SEEDS, 6, 5), noise(SEEDS, STEPS, ENVS, ROBOTS, 6)
    initialise(layer, generators(0, 1, 2))
    nn.init.normal_(layer.bias, generator=generators(3)[0])
    for seed, y in enumerate(layer(x)):
        expected = nn.functional.linear(x[seed], layer.weight[seed].T, layer.bias[seed, 0])
        torch.testing.assert_close(y, expected)


def test_robots_that_do_not_share_weights_have_their_own() -> None:
    layer, x = Dense(SEEDS * ROBOTS, 6, 5), noise(SEEDS, STEPS, ENVS, ROBOTS, 6)
    initialise(layer, generators(0, 1, 2))
    nn.init.normal_(layer.bias, generator=generators(3)[0])
    y = layer(x)
    for seed in range(SEEDS):
        for robot in range(ROBOTS):
            weight, bias = layer.weight[seed * ROBOTS + robot], layer.bias[seed * ROBOTS + robot, 0]
            torch.testing.assert_close(
                y[seed, ..., robot, :], nn.functional.linear(x[seed, ..., robot, :], weight.T, bias)
            )


def test_the_seed_decides_the_first_weights_and_the_other_seeds_do_not() -> None:
    def start(*seeds: int) -> list[Tensor]:
        network = nn.Sequential(Dense(2 * len(seeds), 6, 5, gain=2.0), Dense(2 * len(seeds), 5, 9, gain=0.5))
        initialise(network, generators(*seeds))
        return [weight.detach() for weight in network.parameters()]

    together = start(7, 8, 9)
    for whole, alone in zip(together, start(8), strict=True):
        assert torch.equal(whole[2:4], alone)
    wide, _, tall, _ = together
    assert not torch.allclose(wide[0], wide[1])  # neither do the robots of a seed begin alike
    # Orthogonal: no direction of the input is lost or stretched more than another.
    torch.testing.assert_close(wide[0].T @ wide[0], 4 * torch.eye(5))
    torch.testing.assert_close(tall[0] @ tall[0].T, 0.25 * torch.eye(5))


@pytest.fixture
def memory() -> GRU:
    layer = GRU(SEEDS, 6, 5)
    initialise(layer, generators(0, 1, 2))
    for dense in (layer.new, layer.old):
        nn.init.normal_(dense.bias, generator=generators(3)[0])
    return layer


def test_the_memory_is_the_gru_of_pytorch(memory: GRU) -> None:
    x, start = noise(SEEDS, STEPS, ENVS, ROBOTS, 6), noise(SEEDS, ENVS, ROBOTS, 5)
    restart = torch.zeros(SEEDS, STEPS, ENVS, dtype=torch.bool)
    restart[:, 3, 1] = True  # the second warehouse begins another episode at step 3
    y, last = memory(x, start, restart)
    for seed in range(SEEDS):
        theirs = nn.GRU(6, 5)
        for name, layer in (("ih", memory.new), ("hh", memory.old)):
            getattr(theirs, f"weight_{name}_l0").data = layer.weight[seed].T.clone()
            getattr(theirs, f"bias_{name}_l0").data = layer.bias[seed, 0].clone()
        torch.testing.assert_close(y[seed, :, 0], theirs(x[seed, :, 0], start[seed, None, 0].contiguous())[0])
        torch.testing.assert_close(y[seed, :3, 1], theirs(x[seed, :3, 1], start[seed, None, 1].contiguous())[0])
        torch.testing.assert_close(y[seed, 3:, 1], theirs(x[seed, 3:, 1])[0])
    assert torch.equal(last, y[:, -1])


def test_a_whole_sequence_gives_the_same_as_step_by_step(memory: GRU) -> None:
    x, state = noise(SEEDS, STEPS, ENVS, ROBOTS, 6), noise(SEEDS, ENVS, ROBOTS, 5)
    restart = noise(SEEDS, STEPS, ENVS) < 0
    whole, _ = memory(x, state, restart)
    for t in range(STEPS):
        y, state = memory(x[:, t : t + 1], state, restart[:, t : t + 1])
        torch.testing.assert_close(y[:, 0], whole[:, t])


def test_the_gradient_goes_back_no_further_than_its_span() -> None:
    layer = GRU(1, 6, 5, span=3)
    initialise(layer, generators(0))
    x = noise(1, 6, 1, 1, 6).requires_grad_()
    y, _ = layer(x, torch.zeros(1, 1, 1, 5), torch.zeros(1, 6, 1, dtype=torch.bool))
    (gradient,) = torch.autograd.grad(y[:, 5].sum(), x)
    assert plain(gradient.abs().sum(dim=(0, 2, 3, 4)).gt(0)) == [False, False, False, True, True, True]


@pytest.fixture
def listener() -> Listener:
    layer = Listener(1, 6, bits=8, heads=2)
    initialise(layer, generators(0))
    return layer


def test_a_robot_hears_only_who_is_near(listener: Listener) -> None:
    own, said = noise(1, ROBOTS, 6), torch.where(noise(1, ROBOTS, 8) > 0, 1.0, -1.0)
    near = torch.tensor([[[False, True, False, False], [True, False, True, False], [False] * 4, [False] * 4]])
    heard = listener(own, said, near)
    assert heard.shape == (1, ROBOTS, 16)
    assert not heard[0, 2:].any()  # they are alone
    only = heard[0, 0].view(2, 8)  # one voice: its bits, more or less loud in each head
    torch.testing.assert_close(only / only[:, :1], (said[0, 1] / said[0, 1, 0]).expand(2, 8))

    other = said.clone()
    other[0, 2:] *= -1
    changed = (listener(own, other, near) != heard).any(-1)
    assert plain(changed) == [[False, True, False, False]]


def test_who_speaks_first_does_not_matter(listener: Listener) -> None:
    own, said, near = noise(1, ROBOTS, 6), noise(1, ROBOTS, 8), noise(1, ROBOTS, ROBOTS) > 0
    order = torch.tensor([2, 0, 3, 1])
    moved = listener(own[:, order], said[:, order], near[:, order][:, :, order])
    torch.testing.assert_close(moved, listener(own, said, near)[:, order])
