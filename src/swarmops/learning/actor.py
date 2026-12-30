"""What every robot runs: from what it sees, hears and remembers to one number per action."""

import math
from typing import Final

import torch
from torch import Tensor, nn

from swarmops.contracts.grid import Action
from swarmops.learning import messages
from swarmops.learning.features import Reader
from swarmops.learning.networks import Body, Dense, Listener
from swarmops.learning.types import Inputs, Network

_HEADS: Final = 4  # kinds of message that a robot can look for at once


def explore(values: Tensor, share: Tensor) -> Tensor:
    """Log-probabilities of doing what seems best but for a `share` of the times, split among the other useful actions.

    values [..., 5], with minus infinity for the useless ones. No action is ever less likely than another that seems
    worse: with a share of 1, all of them are equally likely.
    """
    useful = values.isfinite()
    count = useful.sum(dim=-1, keepdim=True).to(values.dtype)
    others = torch.minimum(share, (count - 1) / count) / (count - 1).clamp(min=1)
    best = nn.functional.one_hot(values.argmax(dim=-1), values.shape[-1]) != 0
    return torch.where(best, 1 - others * (count - 1), others).log().masked_fill(torch.logical_not(useful), -math.inf)


class Actor(nn.Module):
    """The same network for a policy and for the values of the actions.

    It never reads `Inputs.central`. Of the other robots it only knows what the window shows and, at level 3, the bits
    that they send.
    """

    def __init__(self, network: Network, runs: int, *, span: int = 20) -> None:
        """`span` is how many steps the gradient goes back through the memory."""
        super().__init__()
        groups, talks = runs * (network.robots or 1), network.messages is not None
        self._network = network
        self._voice = messages.BITS if talks else 0
        self.keeps = network.memory + self._voice  # numbers per robot from one step to the next
        self.reader = Reader(network.spec)
        self.body = Body(
            groups,
            self.reader.outputs,
            len(Action),
            hidden=network.hidden,
            memory=network.memory,
            beside=_HEADS * self._voice,
            gain=1.0 if network.exploration is not None else 0.01,  # a policy begins with every action equally likely
            span=span,
        )
        self.listener = Listener(groups, network.hidden, bits=messages.BITS, heads=_HEADS) if talks else None
        self.speaker = Dense(groups, network.hidden, messages.BITS, gain=1.0) if network.messages == "learned" else None

    def forward(self, inputs: Inputs, kept: Tensor, restart: Tensor) -> tuple[Tensor, Tensor]:
        """Whole sequences: inputs [S, T, E, A, ...], kept [S, E, A, keeps], and restart [S, T, E], who begins another
        episode at each step.

        It returns [S, T, E, A, 5], with minus infinity for the actions that would do nothing, and what the robots keep
        after the last step. Waiting is always allowed.
        """
        encoded = self.body.encode(self.reader(inputs))
        memory, voice = kept[..., : self.keeps - self._voice], kept[..., self.keeps - self._voice :]
        if self.listener is not None:
            # What a robot says comes from what it sees, and not from what it hears. A message does not travel from
            # robot to robot, and those of a whole sequence are written at once.
            said = messages.written(inputs) if self.speaker is None else messages.binary(self.speaker(encoded))
            heard = messages.one_step_later(said, voice, restart)
            encoded = torch.cat([encoded, self.listener(encoded, heard, self._audible(inputs, heard))], dim=-1)
            voice = said[:, -1]
        scores, memory = self.body(encoded, memory, restart)
        scores = scores.masked_fill(torch.logical_not(self.reader.useful(inputs)), -math.inf)
        return scores, torch.cat([memory, voice], dim=-1)

    def step(self, inputs: Inputs, kept: Tensor) -> tuple[Tensor, Tensor]:
        """A single step: inputs [S, E, A, ...], to [S, E, A, 5]."""
        restart = torch.zeros(len(kept), 1, kept.shape[1], dtype=torch.bool, device=kept.device)
        scores, kept = self(inputs.map(lambda field: field.unsqueeze(1)), kept, restart)
        return scores.squeeze(1), kept

    @staticmethod
    def _audible(inputs: Inputs, heard: Tensor) -> Tensor:
        """[..., A, A]: those who are near and have said something."""
        if inputs.position is None:
            raise ValueError("this network has to know who is near, and `position` is missing")
        return messages.near(inputs.position) & (heard != 0).any(dim=-1).unsqueeze(-2)
