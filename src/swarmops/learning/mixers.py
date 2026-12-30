"""How much the team expects, given what each robot expects of its own action.

With both mixtures the best joint action is the best action of each robot, so each one can choose on its own.
"""

import torch
from torch import Tensor, nn

from swarmops.learning.networks import Dense


def total(values: Tensor) -> Tensor:
    """VDN: the sum over the robots, the last dimension."""
    return values.sum(dim=-1)


def monotonic(values: Tensor, weights: Tensor, shift: Tensor, combine: Tensor, offset: Tensor) -> Tensor:
    """QMIX: a layer of M numbers and an output, whose weights depend on the state and are never negative.

    values [..., A], weights [..., A, M], shift [..., M], combine [..., M] and offset [...].
    """
    hidden = nn.functional.elu((values.unsqueeze(-1) * weights.abs()).sum(dim=-2) + shift)
    return (hidden * combine.abs()).sum(dim=-1) + offset


class Monotonic(nn.Module):
    """Writes the weights of the mixture of QMIX for any number of robots.

    The original has a column of weights for each robot number. Here those of a robot come from what it sees and from
    the mean over the whole warehouse.
    """

    def __init__(self, groups: int, inputs: int, *, hidden: int = 64, width: int = 32) -> None:
        super().__init__()
        self.first = Dense(groups, inputs, hidden)
        self.weights = Dense(groups, 2 * hidden, width, gain=1.0)
        self.combine = Dense(groups, hidden, width, gain=1.0)
        # These two do not depend on what the robots expect, and begin by adding nearly nothing.
        self.shift = Dense(groups, hidden, width, gain=0.01)
        self.offset = nn.Sequential(Dense(groups, hidden, width), nn.ReLU(), Dense(groups, width, 1, gain=0.01))

    def forward(self, values: Tensor, seen: Tensor) -> Tensor:
        """values [S, ..., A] and seen [S, ..., A, inputs], to [S, ...]."""
        each = torch.relu(self.first(seen))
        summary = each.mean(dim=-2, keepdim=True)
        weights = self.weights(torch.cat([each, summary.expand_as(each)], dim=-1))
        shift, combine, offset = (layer(summary).squeeze(-2) for layer in (self.shift, self.combine, self.offset))
        return monotonic(values, weights, shift, combine, offset.squeeze(-1))
