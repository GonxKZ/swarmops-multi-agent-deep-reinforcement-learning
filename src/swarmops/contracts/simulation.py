"""Rules of the game and the interface of a simulator that steps many warehouses at once.

Shapes: E warehouses, A robots per warehouse, S shelves, V = 2 * sensor_range + 1 cells per side of a window.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Final, Protocol, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from swarmops.contracts.config import Strict
from swarmops.contracts.maps import WarehouseMap

# Limits of the arrays of `StateView`: `busy` has 16 bits, `energy` 32 with sign, and the totals of an episode, 32.
LONGEST_EPISODE: Final = 100_000
type Cost = Annotated[int, Field(ge=0, le=10_000)]
type Delay = Annotated[int, Field(ge=0, le=60_000)]


class Tie(StrEnum):
    """Who enters a free cell when the queues behind two robots are equally long."""

    RANDOM = "random"  # a fresh draw every step
    INDEX = "index"  # the lowest robot number
    GIVEN = "given"  # whoever has the lowest key in `Simulator.set_priority`


class Energy(Strict):
    """Whole energy units. The costs are placeholders chosen by hand, not measured on a robot."""

    capacity: Annotated[int, Field(ge=0, le=1_000_000_000)] = 0  # 0 turns the accounting off
    wait: Cost = 0
    move: Cost = 2
    move_loaded: Cost = 3
    turn: Cost = 1
    toggle: Cost = 2
    charge: Cost = 20  # recovered in each step on a charger


class Rules(Strict):
    """Everything that decides an episode, apart from the map and the seeds. The defaults are those of RWARE 2.0.0,
    except for ties and for shelves in the air."""

    robots: Annotated[int, Field(ge=1, le=255)]  # each one shows its neighbours a number from 1 to 255
    # Closed loop: orders open at all times, and with those that the robots carry, no more than the shelves of the map.
    # Open loop: how many may be pending.
    open_orders: Annotated[int, Field(ge=1, le=65_535)]
    # Mean of a Poisson process; None closes the loop.
    arrivals_per_step: Annotated[float, Field(ge=0.0, le=1000.0)] | None = None
    reissue_lifted: bool = False  # closed loop: may a shelf be requested while a robot carries it? RWARE says yes
    episode_steps: Annotated[int, Field(ge=1, le=LONGEST_EPISODE)] = 500
    sensor_range: Annotated[int, Field(ge=1, le=15)] = 1
    following: bool = True  # may a robot enter a cell that another one leaves in the same step?
    tie: Tie = Tie.RANDOM
    energy: Energy = Energy()
    lift_steps: Annotated[Delay, Field(ge=1)] = 1
    service_steps: Delay = 0
    fault_probability: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0  # per robot and step
    fault_steps: Annotated[Delay, Field(ge=1)] = 1
    sensor_dropout: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0  # chance that a visible cell comes out UNSEEN


@dataclass(frozen=True, slots=True)
class Batch:
    """How many warehouses to run and which random numbers they get.

    Warehouse `n` always plays map `n % len(maps)`, whatever the batch it is in. `threads` never changes a result.
    """

    envs: int = 1
    first_env: int = 0
    seed: int = 0  # starting cells, ties, faults and sensors
    demand_seed: int = 0  # which shelves are requested, and when
    threads: int = 1


@dataclass(frozen=True, slots=True)
class Layout:
    """Cell ids count a border of walls as wide as the sensor, so that no window leaves the array.

    The box is that of the tallest and the widest map of the batch; the others are filled up with walls.
    """

    height: int
    width: int
    border: int

    @property
    def stride(self) -> int:
        return self.width + 2 * self.border

    def cell(self, row: int, column: int) -> int:
        return (row + self.border) * self.stride + column + self.border

    def position(self, cell: int) -> tuple[int, int]:
        row, column = divmod(cell, self.stride)
        return row - self.border, column - self.border


@dataclass(slots=True)
class StepArrays:
    """Memory that the caller lends to `reset` and `step`; a field left at None is not computed.

    It is usually a slice `buffer[t]`. dtype, shape and contiguity have to be exact: nothing is converted or copied.
    """

    window: NDArray[np.uint16] | None = None  # [E, A, V, V] cell codes, north up
    allowed: NDArray[np.uint8] | None = None  # [E, A] bit k: action k would do something if nobody got in the way
    events: NDArray[np.uint32] | None = None  # [E, A] Event
    reward: NDArray[np.float32] | None = None  # [E, A] orders delivered by the robot in this step
    # [E, A] steps that the delivered order had waited. With `reissue_lifted` it can be 0, as in RWARE: a station asks
    # for the shelf that waits at the next one, which delivers it in that same step.
    wait: NDArray[np.uint32] | None = None
    truncated: NDArray[np.bool_] | None = None  # [E] the time limit cut the episode; a warehouse never terminates
    rware: NDArray[np.float32] | None = None  # [E, A, 8 + 7 * V * V] the vector of RWARE, only to compare with it

    @classmethod
    def allocate(cls, envs: int, robots: int, sensor_range: int, *, rware: bool = False) -> Self:
        side = 2 * sensor_range + 1
        shape = (envs, robots)
        return cls(
            window=np.zeros((*shape, side, side), np.uint16),
            allowed=np.zeros(shape, np.uint8),
            events=np.zeros(shape, np.uint32),
            reward=np.zeros(shape, np.float32),
            wait=np.zeros(shape, np.uint32),
            truncated=np.zeros(envs, np.bool_),
            rware=np.zeros((*shape, 8 + 7 * side * side), np.float32) if rware else None,
        )


class StateView(Protocol):
    """Read-only arrays over the memory of the simulator. They change with the next step: copy what has to last.

    Shelf k starts the episode in the k-th storage cell of its map, in reading order. S is that of the map with the most
    shelves: the others leave a tail of NONE.
    """

    @property
    def episode(self) -> NDArray[np.uint32]: ...  # [E]
    @property
    def step(self) -> NDArray[np.uint32]: ...  # [E]
    @property
    def rejected(self) -> NDArray[np.uint32]: ...  # [E] open loop: orders of this episode that found the list full
    @property
    def cells(self) -> NDArray[np.uint16]: ...  # [E, A]
    @property
    def headings(self) -> NDArray[np.uint16]: ...  # [E, A]
    @property
    def loads(self) -> NDArray[np.uint16]: ...  # [E, A] shelf, or NONE
    @property
    def busy(self) -> NDArray[np.uint16]: ...  # [E, A] steps left without obeying
    @property
    def energy(self) -> NDArray[np.int32]: ...  # [E, A]
    @property
    def shelf_cells(self) -> NDArray[np.uint16]: ...  # [E, S] a carried shelf is where its robot is
    @property
    def shelf_since(self) -> NDArray[np.uint32]: ...  # [E, S] step of its oldest pending order, or 2**32 - 1
    @property
    def codes(self) -> NDArray[np.uint16]: ...  # [E, height + 2 * border, stride]
    @property
    def counters(self) -> NDArray[np.uint32]: ...  # [E, A, len(Counter)]


class Simulator(Protocol):
    """Steps E independent warehouses. It never resets by itself: the last observation stays until `reset`, and stepping
    a warehouse whose episode is over is an error."""

    @property
    def rules(self) -> Rules: ...
    @property
    def batch(self) -> Batch: ...
    @property
    def maps(self) -> tuple[WarehouseMap, ...]: ...
    @property
    def layout(self) -> Layout: ...
    @property
    def state(self) -> StateView: ...
    @property
    def rules_version(self) -> int: ...  # goes up when the same inputs give another episode

    def reset(self, out: StepArrays, mask: NDArray[np.bool_] | None = None) -> None:
        """Start the next episode of the marked warehouses: number 0 in the first call, which cannot leave any out.

        It writes `window`, `allowed` and `rware` of all the warehouses, also of those that go on, and nothing else.
        """
        ...

    def step(self, actions: NDArray[np.uint8], out: StepArrays) -> None: ...

    def restart(self, env: int, episode: int) -> None:
        """Jump to the start of any episode without playing the previous ones."""
        ...

    def orders(self, env: int) -> NDArray[np.uint32]:
        """[pending, 2]: shelf and step in which each pending order appeared, oldest first."""
        ...

    def distances(
        self, goal: int, *, loaded: bool, map_index: int = 0, turns: bool = True, env: int | None = None
    ) -> NDArray[np.uint16]:
        """[height, width, 4]: actions left to reach `goal`, or cells when `turns` is false; NONE if there is no way.

        A loaded robot avoids the shelves at rest: all of them in their places, or where they are now in `env`. Then the
        map is that of the warehouse, whatever `map_index` says.
        """
        ...

    def set_priority(self, keys: NDArray[np.uint32]) -> None: ...  # [E, A]; a ValueError unless the tie is Tie.GIVEN
    def snapshot(self, env: int) -> bytes:
        """A copy from which the warehouse with the same number, map, rules and seeds goes on, in this batch or in
        another one. It does not hold the keys of `set_priority`."""
        ...

    def restore(self, env: int, data: bytes) -> None:
        """Go on from a copy. One that is damaged, or that comes from any other warehouse, is a ValueError."""
        ...

    def digest(self, env: int) -> int:
        """64 bits that sum up the state. The value is the same in every implementation and in any batch: it takes the
        cells as rows and columns of the map, because a cell id depends on the size of the other maps."""
        ...


class SimulatorFactory(Protocol):
    def __call__(self, rules: Rules, batch: Batch, maps: Sequence[WarehouseMap]) -> Simulator: ...
