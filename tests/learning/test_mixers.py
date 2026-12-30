"""From the value of each robot to that of the team."""

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from learning.scenes import plain
from torch import Tensor

from swarmops.learning import mixers
from swarmops.learning.networks import initialise

ROBOT = 6  # numbers that the mixer reads of each robot


def mixer(seed: int = 0) -> mixers.Monotonic:
    network = mixers.Monotonic(1, ROBOT)
    initialise(network, [torch.Generator().manual_seed(seed)])
    return network


def test_the_mixture_by_hand() -> None:
    # One hidden number per column: [1*|1| + 2*|-3| - 9, 1*|2| + 2*|0| + 1] = [-2, 3], and elu(-2) = e**-2 - 1.
    values = torch.tensor([1.0, 2.0])
    weights, shift = torch.tensor([[1.0, 2.0], [-3.0, 0.0]]), torch.tensor([-9.0, 1.0])
    team = mixers.monotonic(values, weights, shift, torch.tensor([-1.0, 2.0]), torch.tensor(10.0))
    assert team.item() == pytest.approx((2.718281828**-2 - 1) + 2 * 3 + 10)


@settings(deadline=None)
@given(seed=st.integers(0, 2**32 - 1), robots=st.integers(1, 12), size=st.floats(0.01, 100))
def test_the_team_never_loses_when_a_robot_gains(seed: int, robots: int, size: float) -> None:
    random = torch.Generator().manual_seed(seed)
    seen = size * torch.randn(1, 3, 2, robots, ROBOT, generator=random)
    values = (size * torch.randn(1, 3, 2, robots, generator=random)).requires_grad_()
    network = mixer(seed)
    for weight in network.parameters():  # not only those that a mixer has when it begins
        weight.data += size * torch.randn(weight.shape, generator=random)
    (slope,) = torch.autograd.grad(network(values, seen).sum(), values)
    assert (slope >= 0).all()


@pytest.mark.parametrize("part", ["weights", "combine"])
def test_what_a_robot_is_worth_depends_on_what_the_warehouse_is_like(part: str) -> None:
    random, network = torch.Generator().manual_seed(0), mixer()
    for name in {"weights", "combine", "shift"} - {part}:  # these say the same of any warehouse
        layer = network.get_submodule(name)
        for tensor, value in zip(layer.parameters(), (0.0, 1.0), strict=True):
            tensor.data.fill_(value)

    def slope(seen: Tensor) -> Tensor:
        values = torch.ones(1, 1, 1, 3).requires_grad_()
        return torch.autograd.grad(network(values, seen).sum(), values)[0].flatten()

    seen = torch.randn(1, 1, 1, 3, ROBOT, generator=random)
    other = seen.clone()
    other[..., 2, :] += 1  # only the last robot sees something else
    assert not torch.allclose(slope(seen)[:2], slope(other)[:2])


def test_the_order_of_the_robots_does_not_change_the_team() -> None:
    random, network = torch.Generator().manual_seed(0), mixer()
    seen, values = torch.randn(1, 5, 2, 4, ROBOT, generator=random), torch.randn(1, 5, 2, 4, generator=random)
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(network(values[..., order], seen[..., order, :]), network(values, seen))


def test_a_sum_is_the_other_mixture() -> None:
    assert plain(mixers.total(torch.tensor([[1.0, 2.0, -4.0]]))) == [-1.0]
