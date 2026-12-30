"""One step of Adam for many runs at once, each with its own learning rate and its own limit."""

import pytest
import torch
from learning.scenes import plain
from torch import nn

from swarmops.learning.optimiser import Optimiser


def weights(*rows: list[float]) -> nn.Parameter:
    return nn.Parameter(torch.tensor(rows))


def test_a_gradient_is_shortened_without_looking_at_the_other_seeds() -> None:
    some, other = weights([0.0, 0.0], [0.0, 0.0]), weights([0.0], [0.0])
    some.grad, other.grad = torch.tensor([[2.0, 4.0], [0.2, 0.4]]), torch.tensor([[4.0], [0.4]])
    optimiser = Optimiser([some, other], rates=[0.1, 0.1], limit=3.0)
    norms = optimiser.clip()
    torch.testing.assert_close(norms, torch.tensor([6.0, 0.6]))  # before shortening them
    torch.testing.assert_close(some.grad, torch.tensor([[1.0, 2.0], [0.2, 0.4]]))
    torch.testing.assert_close(other.grad, torch.tensor([[2.0], [0.4]]))


def test_the_robots_of_a_seed_share_its_limit() -> None:
    each = weights([0.0], [0.0], [0.0], [0.0])  # two seeds with two robots each
    each.grad = torch.tensor([[3.0], [4.0], [0.3], [0.4]])
    torch.testing.assert_close(Optimiser([each], rates=[0.1, 0.1], limit=1.0).clip(), torch.tensor([5.0, 0.5]))
    torch.testing.assert_close(each.grad, torch.tensor([[0.6], [0.8], [0.3], [0.4]]))


@pytest.mark.usefixtures("double")
def test_each_seed_takes_the_steps_of_adam_with_its_own_rate() -> None:
    random = torch.Generator().manual_seed(0)
    start = torch.randn(3, 4, 5, generator=random)
    ours, rates = nn.Parameter(start.clone()), [1e-3, 1e-2, 3e-4]
    optimiser = Optimiser([ours], rates, limit=1e9)
    alone = [nn.Parameter(row.clone()) for row in start]
    theirs = [torch.optim.Adam([row], lr=rate, eps=1e-5) for row, rate in zip(alone, rates, strict=True)]
    for _ in range(20):
        gradient = torch.randn(start.shape, generator=random)
        ours.grad = gradient.clone()
        optimiser.step()
        for row, adam, its in zip(alone, theirs, gradient, strict=True):
            row.grad = its.clone()
            adam.step()  # pyright: ignore[reportUnknownMemberType] - PyTorch does not say it
    torch.testing.assert_close(ours.detach(), torch.stack([row.detach() for row in alone]), atol=1e-14, rtol=0)


def test_it_goes_on_from_its_state() -> None:
    def train(weight: nn.Parameter, optimiser: Optimiser, steps: range) -> None:
        for step in steps:
            weight.grad = torch.full_like(weight, 1.0 / (1 + step))
            optimiser.step()

    whole, half = weights([1.0, 2.0]), weights([1.0, 2.0])
    train(whole, Optimiser([whole], rates=[0.1], limit=1.0), range(6))
    before = Optimiser([half], rates=[0.1], limit=1.0)
    train(half, before, range(3))
    after = Optimiser([half], rates=[0.1], limit=1.0)
    after.load_state_dict(before.state_dict())
    train(half, after, range(3, 6))
    assert plain(half) == plain(whole)
