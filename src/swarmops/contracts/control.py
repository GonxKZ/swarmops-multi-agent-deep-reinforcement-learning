"""Who decides what: a dispatcher gives each robot an order, a controller moves the robots.

A planner is a controller that sees everything. A policy only receives an `Observation`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Literal, Protocol, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import NonNegativeInt

from swarmops.contracts.config import Seed, Strict
from swarmops.contracts.grid import NONE
from swarmops.contracts.simulation import Simulator, StepArrays


class Level(IntEnum):
    """What a controller knows. The level is a factor of the experiments, never a detail of a method."""

    LOCAL = 1  # its own window, heading and load, as in RWARE
    GOAL = 2  # and where it has to go
    MESSAGES = 3  # and what its neighbours send
    GLOBAL = 4  # the whole warehouse


@dataclass(slots=True)
class Goals:
    """What each robot is after: what the management system of the warehouse would tell it."""

    task: NDArray[np.uint8]  # [E, A] Task
    cell: NDArray[np.uint16]  # [E, A] where to go now, or NONE
    shelf: NDArray[np.uint16]  # [E, A] shelf of the order, or NONE
    # [E, A] actions left with nobody in the way: to deliver, for a robot that fetches (lifting included) or delivers;
    # to leave the shelf, for one that stows; to arrive, for one that goes to a charger; 0 for an idle one.
    remaining: NDArray[np.uint16]

    @classmethod
    def allocate(cls, envs: int, robots: int) -> Self:
        shape = (envs, robots)
        return cls(
            np.zeros(shape, np.uint8),
            np.full(shape, NONE, np.uint16),
            np.full(shape, NONE, np.uint16),
            np.zeros(shape, np.uint16),
        )


class Dispatcher(Protocol):
    """Shares orders, free storage cells and chargers out among the robots."""

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None: ...

    def assign(self, simulator: Simulator, goals: Goals) -> None:
        """Write the goals of this step. Robots with a shelf keep their order.

        It is called before deciding, and once more after the last step of an episode or of a training segment. Asked
        twice in the same step, it answers the same.
        """
        ...

    # What it remembers from one step to the next, such as who had each order. A training run saves it to go on exactly.
    def state_dict(self) -> dict[str, NDArray[Any]]: ...
    def load_state_dict(self, state: Mapping[str, NDArray[Any]]) -> None: ...


class ObservationSpec(Strict):
    """What a policy was trained to read. It is stored next to the weights.

    `Observation.position` is filled with absolute coordinates, where the network reads it, and at level 3, where it
    only serves to find out who is near enough to be heard: moving the whole map must not change a single score.
    """

    level: Literal[1, 2, 3] = 2
    sensor_range: int = 1
    coordinates: Literal["relative", "absolute"] = "relative"  # absolute lets a network memorise a map
    identity: Literal["mark", "index"] = "mark"  # `marks` drawn every episode, or fixed by the number of the robot


BODY = ("heading", "loaded", "energy", "busy")  # energy goes from 0 to 255; busy stops at 255
# Offsets are cells in the frame of the robot; `remaining` counts pairs of actions. Then one value per cell of the
# window, in its order: how many cells closer to the goal it is, or -128 when the robot cannot stand there. Walls and
# distances come from the map; a shelf in the way of a loaded robot only counts where the sensor has not failed.
ROUTE = ("task", "forward", "right", "remaining")


@dataclass(frozen=True, slots=True)
class Observation:
    """All that the robots know when they decide. There is no way back from here to the simulator."""

    window: NDArray[np.uint16]  # [E, A, V, V] cell codes, north up
    allowed: NDArray[np.uint8]  # [E, A] bit k: action k would do something if nobody got in the way
    body: NDArray[np.uint8]  # [E, A, len(BODY)]
    marks: NDArray[np.uint8]  # [E, A, V, V] identity of each visible robot, from 1 to 255; 0 where there is none
    route: NDArray[np.int8] | None = None  # [E, A, len(ROUTE) + V * V], from level 2
    position: NDArray[np.int16] | None = None  # [E, A, 2] row and column, only when the spec asks for it


class Weights(Strict):
    """Which trained network moved the robots. It goes with every result and every recorded episode."""

    sha256: str  # of the safetensors file
    run: str  # fingerprint of the training configuration
    training_seed: Seed
    decisions: NonNegativeInt  # that the seed had made when the file was written
    commit: str  # of the code that trained it


class Policy(Protocol):
    """A trained network. It has to work for any number of warehouses and, if the robots share it, of robots."""

    @property
    def spec(self) -> ObservationSpec: ...
    @property
    def weights(self) -> Weights | None: ...  # None until it is saved

    def reset(self, envs: int, robots: int, mask: NDArray[np.bool_] | None = None) -> None:
        """Forget what the marked warehouses remembered."""
        ...

    def score(self, observation: Observation, out: NDArray[np.float32]) -> None:
        """[E, A, 5]: log-probability of each action; minus infinity when it is not allowed.

        A network that estimates values gives the exploration it ended with: nearly always the best action, and the
        rest in equal shares.
        """
        ...


class ActionRule(Protocol):
    """Turns the scores of a policy into actions: sampling, the most likely one, or without collisions."""

    @property
    def level(self) -> Level:
        """What the rule itself looks at. A rule that sees every robot makes the whole controller GLOBAL."""
        ...

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None: ...

    def choose(self, simulator: Simulator, scores: NDArray[np.float32], actions: NDArray[np.uint8]) -> None: ...


class Controller(Protocol):
    """What the evaluation runs."""

    @property
    def level(self) -> Level: ...  # of a policy: the higher of its own level and that of its action rule
    @property
    def weights(self) -> Weights | None: ...  # None in a planner

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None: ...

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        """`step` holds what the last `reset` or `step` wrote: a policy reads its window and useful actions there."""
        ...

    def notes(self, env: int) -> Mapping[str, int]:
        """Counts of the current episode that no trace shows, such as plans that failed."""
        ...
