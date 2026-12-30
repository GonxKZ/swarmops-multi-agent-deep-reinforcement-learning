"""Data that the training loop hands to a learner. It is the only thing they share.

S independent runs learn at once: the seed is always the first dimension, and nothing is averaged over it.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from pydantic import PositiveInt
from torch import Tensor

from swarmops.contracts.config import Seed, Strict
from swarmops.contracts.control import ObservationSpec


class Shape(Strict):
    """Sizes that a learner needs before it sees any data."""

    seeds: tuple[Seed, ...]  # one independent run each; they decide weights, exploration and minibatches
    spec: ObservationSpec
    central: int  # numbers per robot that only the critic or the mixer reads
    robots: PositiveInt  # only for a network that they do not share; any other has to work with any number


@dataclass(slots=True)
class Inputs:
    """The fields of `Observation`, as tensors. The leading dimensions are [S, E, A] or [S, T, E, A]."""

    window: Tensor  # int16, same bits as the cell codes
    allowed: Tensor  # uint8
    body: Tensor  # uint8
    marks: Tensor  # uint8
    route: Tensor | None  # int8
    position: Tensor | None  # int16
    central: Tensor | None  # float32 [..., Shape.central]; None when only the actor runs, because it never reads it


@dataclass(slots=True)
class Decision:
    action: Tensor  # uint8 [S, E, A]
    log_prob: Tensor | None  # float32 [S, E, A], only when the learner needs it back
    memory: Tensor  # float32 [S, E, A, H]; H is 0 in a network without memory


@dataclass(slots=True)
class Sequences:
    """T consecutive steps of E warehouses. Step T is there only to value the state after the last action."""

    inputs: Inputs  # [S, T + 1, E, A, ...]
    action: Tensor  # uint8 [S, T, E, A]
    log_prob: Tensor | None  # float32 [S, T, E, A]
    reward: Tensor  # float32 [S, T, E, A], what each robot is paid; `vdn` and `qmix` average it over the robots
    ended: Tensor  # bool [S, T, E]: nothing comes after this step, the next value is zero
    cut: Tensor  # bool [S, T, E]: the clock stopped the episode, the next value still counts
    memory: Tensor  # float32 [S, E, A, H], at step 0


class Learner(Protocol):
    """Networks, optimiser and update rule of S runs that never mix."""

    @property
    def on_policy(self) -> bool: ...  # false: the training loop keeps old sequences and samples them

    def initial_memory(self, envs: int, robots: int) -> Tensor: ...

    def act(self, inputs: Inputs, memory: Tensor, progress: float) -> Decision:
        """`progress` goes from 0 to 1 along the training; exploration depends on it."""
        ...

    def learn(self, data: Sequences) -> Mapping[str, Tensor]:
        """One update. Every figure it returns has shape [S]."""
        ...

    def actor(self, run: int) -> Mapping[str, Tensor]:
        """Weights of the policy of `Shape.seeds[run]`, without the seed dimension."""
        ...

    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class LearnerFactory(Protocol):
    """What a module of `swarmops.learning.learners` registers under the name of its algorithm."""

    def __call__(self, shape: Shape, device: torch.device) -> Learner: ...
