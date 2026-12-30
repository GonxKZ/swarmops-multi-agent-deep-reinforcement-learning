"""Layers for many runs at once. The first dimension of a weight is its group: the seed or, when the robots of a seed do
not share weights, the seed and the robot. The data are always [S, ..., A, numbers].

They only take and return tensors: what each number means is the business of whoever calls.
"""

import math
from collections.abc import Sequence
from typing import Final

import torch
from torch import Tensor, nn

_RELU_GAIN: Final = math.sqrt(2)  # half of the numbers become zero after a layer, and this makes up for them


class Dense(nn.Module):
    """A linear layer per group, all in one product."""

    def __init__(self, groups: int, inputs: int, outputs: int, *, gain: float = _RELU_GAIN) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(groups, inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(groups, 1, outputs))
        self.gain = gain  # how large `initialise` makes the weights

    def forward(self, x: Tensor) -> Tensor:
        groups, inputs, outputs = self.weight.shape
        shared = groups == len(x)
        rows = x if shared else x.movedim(-2, 1)
        y = torch.baddbmm(self.bias, rows.reshape(groups, -1, inputs), self.weight)
        y = y.view(*rows.shape[:-1], outputs)
        return y if shared else y.movedim(1, -2)


class GRU(nn.Module):
    """The memory of each robot. The equations are those of `torch.nn.GRU`, which has no room for many runs."""

    def __init__(self, groups: int, inputs: int, size: int, *, span: int = 20) -> None:
        """`span` is how many steps the gradient goes back."""
        super().__init__()
        self.new = Dense(groups, inputs, 3 * size, gain=1.0)  # what to forget, what to keep, and what to write
        self.old = Dense(groups, size, 3 * size, gain=1.0)
        self._span = span

    def forward(self, x: Tensor, memory: Tensor, restart: Tensor) -> tuple[Tensor, Tensor]:
        """x [S, T, E, A, inputs], memory [S, E, A, size], and restart [S, T, E]: who forgets everything before step t.

        It returns the memory after each step, and after the last one.
        """
        news, carried = self.new(x), torch.logical_not(restart)[..., None, None].to(memory.dtype)
        states: list[Tensor] = []
        for t in range(x.shape[1]):
            if t and t % self._span == 0:
                memory = memory.detach()
            memory = memory * carried[:, t]
            reset, update, write = news[:, t].chunk(3, dim=-1)
            old_reset, old_update, old_write = self.old(memory).chunk(3, dim=-1)
            keep = torch.sigmoid(update + old_update)
            candidate = torch.tanh(write + torch.sigmoid(reset + old_reset) * old_write)
            memory = keep * memory + (1 - keep) * candidate
            states.append(memory)
        return torch.stack(states, dim=1), memory


class Listener(nn.Module):
    """Attention over what the robots nearby have said.

    Only the bits of a message travel, so they are what a robot compares and what it adds up. Each head looks for a kind
    of message, and may also decide that none of them matters.
    """

    def __init__(self, groups: int, inputs: int, *, bits: int, heads: int) -> None:
        super().__init__()
        self.query = Dense(groups, inputs, heads * (bits + 1), gain=1.0)
        self._heads = heads

    def forward(self, own: Tensor, said: Tensor, near: Tensor) -> Tensor:
        """own [..., A, inputs], said [..., A, bits] and near [..., A, A]: whether the first robot hears the second.

        It returns [..., A, heads * bits]: zeros for a robot that hears nobody.
        """
        query = self.query(own).unflatten(-1, (self._heads, -1))
        match = torch.einsum("...ahb,...sb->...ahs", query[..., :-1], said) + query[..., -1:]
        match = match.masked_fill(torch.logical_not(near).unsqueeze(-2), -math.inf)
        nobody = torch.zeros_like(match[..., :1])
        attention = torch.cat([match, nobody], dim=-1).softmax(dim=-1)[..., :-1]
        return torch.einsum("...ahs,...sb->...ahb", attention, said).flatten(-2)


class Body(nn.Module):
    """Two layers and an output. In a network with memory, the memory is the second layer."""

    def __init__(  # noqa: PLR0913 - the sizes of a network
        self, groups: int, inputs: int, outputs: int, *, hidden: int, memory: int, beside: int, gain: float, span: int
    ) -> None:
        """`beside`: numbers that join those of the first layer, such as what the other robots say."""
        super().__init__()
        self.first = Dense(groups, inputs, hidden)
        joined = hidden + beside
        self.second = GRU(groups, joined, memory, span=span) if memory else Dense(groups, joined, hidden)
        self.last = Dense(groups, memory or hidden, outputs, gain=gain)

    def encode(self, x: Tensor) -> Tensor:
        return torch.relu(self.first(x.to(self.first.weight.dtype)))

    def forward(self, joined: Tensor, memory: Tensor, restart: Tensor) -> tuple[Tensor, Tensor]:
        """Without a memory, [S, E, A, 0] goes in and comes out."""
        if isinstance(self.second, GRU):
            joined, memory = self.second(joined, memory, restart)
        else:
            joined = torch.relu(self.second(joined))
        return self.last(joined), memory


def initialise(network: nn.Module, generators: Sequence[torch.Generator]) -> None:
    """Draw the weights of each seed with its own generator, on the CPU: they do not depend on who learns beside it."""
    for layer in network.modules():
        if isinstance(layer, Dense):
            each = len(layer.weight) // len(generators)
            drawn = torch.empty(layer.weight.shape)
            for group, weight in enumerate(drawn):
                nn.init.orthogonal_(weight, layer.gain, generators[group // each])
            with torch.no_grad():
                layer.weight.copy_(drawn)
