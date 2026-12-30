"""What the five learners have in common: the network of the robots, its randomness, and what is saved to go on."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import torch
from torch import Tensor

from swarmops.learning.actor import Actor
from swarmops.learning.chance import Chance
from swarmops.learning.options import Learning
from swarmops.learning.types import Network, Sequences, Shape


class Part(Protocol):
    """Something that changes while it learns."""

    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Any, /) -> object: ...


class Runs:
    """S independent runs. A learner adds what it needs to `parts`, and then it is saved with the rest."""

    def __init__(
        self, options: Learning, shape: Shape, device: torch.device, exploration: Sequence[float] | None = None
    ) -> None:
        """`exploration` is that of each run when it ends, in the methods that estimate values."""
        talks = shape.spec.level == 3
        if options.messages is not None and not talks:
            raise ValueError(f"`messages` is for the robots of level 3, and these are of level {shape.spec.level}")
        self._networks = [
            Network(
                spec=shape.spec,
                hidden=options.hidden,
                memory=options.memory,
                robots=shape.robots if options.sharing == "none" else None,
                messages=(options.messages or "learned") if talks else None,
                exploration=share,
            )
            for share in (exploration or [None] * len(shape.seeds))
        ]
        self.discount = options.discount
        self.device, self.seeds = device, len(shape.seeds)
        self.groups = self.seeds * (self._networks[0].robots or 1)
        self.robots = Actor(self._networks[0], self.seeds, span=options.span)
        # On the CPU, so that the first weights are the same wherever they are trained.
        self.first = [torch.Generator().manual_seed(seed) for seed in shape.seeds]
        self.chance = Chance([int(torch.randint(2**62, (), generator=first)) for first in self.first], device)
        self.parts: dict[str, Part] = {"actor": self.robots, "chance": self.chance}

    def expect(self, robots: int) -> None:
        """Any number of robots, unless each one has its own weights."""
        owners = self._networks[0].robots
        if owners not in (None, robots):
            raise ValueError(f"these weights are of {owners} robots, one by one, and there are {robots}")

    def network(self, run: int) -> Network:
        return self._networks[run]

    def actor(self, run: int) -> dict[str, Tensor]:
        """Those of a run whose robots do not share weights are [A, inputs, outputs]."""
        each = self.groups // self.seeds
        return {
            name: (weight[run] if each == 1 else weight[run * each : (run + 1) * each]).detach().clone()
            for name, weight in self.robots.named_parameters()
        }

    def state_dict(self) -> dict[str, Any]:
        return {name: part.state_dict() for name, part in self.parts.items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.keys() != self.parts.keys():
            raise ValueError(f"this learner saves {', '.join(self.parts)}, and the file has {', '.join(state)}")
        for name, part in self.parts.items():
            part.load_state_dict(state[name])


def restarts(data: Sequences) -> Tensor:
    """[S, T + 1, E]: at which steps the memory of a warehouse begins again.

    Not at step T: it is still the episode of the last action, also when the clock has just stopped it.
    """
    if data.cut[:, :-1].any():
        raise ValueError("an episode was cut inside a sequence, and what was seen last is not in the data")
    inside = data.ended[:, :-1]
    border = torch.zeros_like(data.ended[:, :1])
    return torch.cat([border, inside, border], dim=1)


def picked(steps: slice, part: Tensor) -> Callable[[Tensor], Tensor]:
    """Take from [S, T, E, ...] some steps of the warehouses that each seed has in `part`, [S, M]."""

    def pick(field: Tensor) -> Tensor:
        times = torch.arange(field.shape[1], device=part.device)[steps]
        seeds = torch.arange(len(part), device=part.device)
        return field[seeds[:, None, None], times[None, :, None], part[:, None, :]]

    return pick
