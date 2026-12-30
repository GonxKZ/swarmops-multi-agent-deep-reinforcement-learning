"""Level 3: what a robot says to those nearby, eight bits in each step.

A bit is -1 or 1, and a message of zeros is silence: that of the first step of an episode, or one that got lost.
"""

from typing import Final

import torch
from torch import Tensor

from swarmops.contracts.control import BODY, ROUTE
from swarmops.contracts.grid import Heading
from swarmops.learning.types import Inputs

BITS: Final = 8
_REACH: Final = 5  # cells, by rows and columns, at which a robot is heard


def near(position: Tensor) -> Tensor:
    """[..., A, A] from the row and the column of each robot: whether the first hears the second."""
    apart = (position.unsqueeze(-2) - position.unsqueeze(-3)).abs().sum(dim=-1)
    return (apart <= _REACH) & torch.logical_not(torch.eye(apart.shape[-1], dtype=torch.bool, device=apart.device))


def binary(numbers: Tensor) -> Tensor:
    """Only the sign travels. A sign has no slope to learn from, so on the way back it passes for a tanh."""
    soft = torch.tanh(numbers)
    return torch.where(numbers > 0, 1.0, -1.0).to(numbers.dtype) + (soft - soft.detach())


def one_step_later(said: Tensor, before: Tensor, restart: Tensor) -> Tensor:
    """What there is to hear in each step: what was said in the previous one, unless it was in another episode.

    said [S, T, E, A, BITS], before [S, E, A, BITS] and restart [S, T, E].
    """
    heard = torch.cat([before.unsqueeze(1), said[:, :-1]], dim=1)
    return heard * torch.logical_not(restart)[..., None, None]


def written(inputs: Inputs) -> Tensor:
    """The message written by hand, to compare the learned one with: the task, in three bits, whether the robot carries
    a shelf, and the side that it wants to leave its cell by: north, east, south or west. If two are as good, the one
    that takes fewer turns."""
    if inputs.route is None:
        raise ValueError("a robot that does not know its goal has nothing to say: `route` is missing")
    heading, loaded = (inputs.body[..., BODY.index(name)].long() for name in ("heading", "loaded"))
    task, closer = inputs.route[..., ROUTE.index("task")].long(), inputs.route[..., len(ROUTE) :]
    side = round(closer.shape[-1] ** 0.5)
    middle = closer.shape[-1] // 2
    beside = closer[..., [middle - side, middle + 1, middle + side, middle - 1]]  # as in `Heading`
    turns = torch.tensor([0, 1, 3, 2], device=heading.device)  # ahead, right, left and behind
    order = (heading.unsqueeze(-1) + turns) % len(Heading)
    gain, best = beside.gather(-1, order).max(dim=-1, keepdim=True)
    towards = torch.arange(len(Heading), device=heading.device) == order.gather(-1, best)
    bits = [*(task >> bit & 1 for bit in (2, 1, 0)), loaded]
    message = torch.cat([torch.stack(bits, dim=-1), (towards & (gain > 0)).long()], dim=-1)
    return (2 * message - 1).to(torch.get_default_dtype())
