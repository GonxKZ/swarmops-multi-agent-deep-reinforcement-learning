"""Data that the training loop hands to a learner. It is the only thing they share.

S independent runs learn at once: the seed is always the first dimension, and nothing is averaged over it.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol, Self

import torch
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator
from torch import Tensor

from swarmops.contracts.config import Seed, Strict
from swarmops.contracts.control import ObservationSpec


class Shape(Strict):
    """Sizes that a learner needs before it sees any data."""

    # One independent run each. A seed decides its weights, its exploration and its minibatches.
    seeds: Annotated[tuple[Seed, ...], Field(min_length=1)]
    spec: ObservationSpec
    central: NonNegativeInt  # numbers per robot that only the critic or the mixer reads
    robots: PositiveInt  # only for a network that they do not share; any other has to work with any number


class Network(Strict):
    """All that it takes to build a policy again, weights apart. `model.json` carries it."""

    spec: ObservationSpec
    hidden: Annotated[int, Field(ge=1, le=4096)] = 128  # numbers in each of its two layers
    # Numbers that a robot keeps from one step to the next, in place of the second layer; 0, none.
    memory: Annotated[int, Field(ge=0, le=4096)] = 0
    robots: Annotated[int, Field(ge=1, le=255)] | None = None  # how many have weights of their own; None, they share
    messages: Literal["learned", "written"] | None = None  # what the robots tell each other, at level 3
    # Of a network that estimates values: how often it ended up doing something other than what seemed best.
    exploration: Annotated[float, Field(ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def _makes_sense(self) -> Self:
        if not 1 <= self.spec.sensor_range <= 15:
            raise ValueError(f"no sensor reaches {self.spec.sensor_range} cells: the rules go from 1 to 15")
        if (self.messages is None) == (self.spec.level == 3):
            raise ValueError("the robots of level 3, and only those, send messages: `messages` says which")
        return self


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

    def map(self, change: Callable[[Tensor], Tensor]) -> "Inputs":
        """The same change to each of the fields that there are."""

        def optional(field: Tensor | None) -> Tensor | None:
            return None if field is None else change(field)

        return Inputs(
            window=change(self.window),
            allowed=change(self.allowed),
            body=change(self.body),
            marks=change(self.marks),
            route=optional(self.route),
            position=optional(self.position),
            central=optional(self.central),
        )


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
    # bool [S, T, E]: the clock stopped the episode, the next value still counts. Only the last step can be cut: step T
    # holds what was seen before the reset, and no other step has room for it.
    cut: Tensor
    memory: Tensor  # float32 [S, E, A, H], at step 0


class Learner(Protocol):
    """Networks, optimiser and update rule of S runs that never mix."""

    @property
    def on_policy(self) -> bool: ...  # false: the training loop keeps old sequences and samples them
    @property
    def central(self) -> bool: ...  # whether it reads `Inputs.central`: nobody has to fill it for one that does not
    @property
    def discount(self) -> float: ...  # what a reward loses per step; a potential has to be paid with the same one

    def initial_memory(self, envs: int, robots: int) -> Tensor:
        """What a robot remembers when an episode begins. The training loop writes it over that of those that begin."""
        ...

    def act(self, inputs: Inputs, memory: Tensor, progress: float) -> Decision:
        """`progress` goes from 0 to 1 along the training; exploration depends on it.

        A critic with memory remembers what it reads: only with one does `inputs` need `central` here.
        """
        ...

    def learn(self, data: Sequences) -> Mapping[str, Tensor]:
        """One update. Every figure it returns has shape [S]."""
        ...

    def network(self, run: int) -> Network:
        """What the policy of `Shape.seeds[run]` is made of."""
        ...

    def actor(self, run: int) -> Mapping[str, Tensor]:
        """A copy of its weights, without the seed dimension."""
        ...

    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class LearnerFactory(Protocol):
    """What a module of `swarmops.learning.learners` registers under the name of its algorithm."""

    def __call__(self, shape: Shape, device: torch.device) -> Learner: ...
