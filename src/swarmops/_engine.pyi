"""
The engine: many warehouses that play at once. `swarmops.simulators.native` makes a `Simulator` of it.
"""

from __future__ import annotations
import collections.abc
import enum
import numpy
import numpy.typing
import typing

__all__: list[str] = ["Batch", "Energy", "Engine", "RULES_VERSION", "Rules", "Tie", "compiler"]

class Tie(enum.Enum):
    GIVEN: typing.ClassVar[Tie]
    INDEX: typing.ClassVar[Tie]
    RANDOM: typing.ClassVar[Tie]
    @classmethod
    def __new__(cls, value): ...

class Energy:
    def __init__(
        self,
        *,
        capacity: typing.SupportsInt | typing.SupportsIndex,
        wait: typing.SupportsInt | typing.SupportsIndex,
        move: typing.SupportsInt | typing.SupportsIndex,
        move_loaded: typing.SupportsInt | typing.SupportsIndex,
        turn: typing.SupportsInt | typing.SupportsIndex,
        toggle: typing.SupportsInt | typing.SupportsIndex,
        charge: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...

class Rules:
    """
    Those of `contracts.simulation`, with each probability as a threshold.
    """
    def __init__(
        self,
        *,
        robots: typing.SupportsInt | typing.SupportsIndex,
        open_orders: typing.SupportsInt | typing.SupportsIndex,
        arrivals: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] | None,
        reissue_lifted: bool,
        episode_steps: typing.SupportsInt | typing.SupportsIndex,
        sensor_range: typing.SupportsInt | typing.SupportsIndex,
        following: bool,
        tie: Tie,
        energy: Energy,
        lift_steps: typing.SupportsInt | typing.SupportsIndex,
        service_steps: typing.SupportsInt | typing.SupportsIndex,
        fault: typing.SupportsInt | typing.SupportsIndex,
        fault_steps: typing.SupportsInt | typing.SupportsIndex,
        dropout: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...

class Batch:
    def __init__(
        self,
        *,
        envs: typing.SupportsInt | typing.SupportsIndex,
        first_env: typing.SupportsInt | typing.SupportsIndex,
        seed: typing.SupportsInt | typing.SupportsIndex,
        demand_seed: typing.SupportsInt | typing.SupportsIndex,
        threads: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...

class Engine:
    def __init__(
        self,
        maps: collections.abc.Sequence[numpy.typing.NDArray[numpy.uint8]],
        *,
        height: typing.SupportsInt | typing.SupportsIndex,
        width: typing.SupportsInt | typing.SupportsIndex,
        rules: Rules,
        batch: Batch,
    ) -> None: ...
    def digest(self, env: typing.SupportsInt | typing.SupportsIndex) -> int: ...
    def distances(
        self,
        goal: typing.SupportsInt | typing.SupportsIndex,
        *,
        loaded: bool,
        map_index: typing.SupportsInt | typing.SupportsIndex,
        turns: bool,
        env: typing.SupportsInt | typing.SupportsIndex | None,
    ) -> numpy.typing.NDArray[numpy.uint16]: ...
    def orders(self, env: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.uint32]: ...
    def reset(
        self,
        mask: numpy.typing.NDArray[numpy.bool_] | None,
        window: numpy.typing.NDArray[numpy.uint16] | None,
        allowed: numpy.typing.NDArray[numpy.uint8] | None,
        events: numpy.typing.NDArray[numpy.uint32] | None,
        reward: numpy.typing.NDArray[numpy.float32] | None,
        wait: numpy.typing.NDArray[numpy.uint32] | None,
        truncated: numpy.typing.NDArray[numpy.bool_] | None,
        rware: numpy.typing.NDArray[numpy.float32] | None,
    ) -> None: ...
    def restart(
        self, env: typing.SupportsInt | typing.SupportsIndex, episode: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    def restore(self, env: typing.SupportsInt | typing.SupportsIndex, data: bytes) -> None: ...
    def set_priority(self, keys: numpy.typing.NDArray[numpy.uint32]) -> None: ...
    def snapshot(self, env: typing.SupportsInt | typing.SupportsIndex) -> bytes: ...
    def step(
        self,
        actions: numpy.typing.NDArray[numpy.uint8],
        window: numpy.typing.NDArray[numpy.uint16] | None,
        allowed: numpy.typing.NDArray[numpy.uint8] | None,
        events: numpy.typing.NDArray[numpy.uint32] | None,
        reward: numpy.typing.NDArray[numpy.float32] | None,
        wait: numpy.typing.NDArray[numpy.uint32] | None,
        truncated: numpy.typing.NDArray[numpy.bool_] | None,
        rware: numpy.typing.NDArray[numpy.float32] | None,
    ) -> None: ...
    @property
    def busy(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def cells(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def clock(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def codes(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def counters(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def energy(self) -> numpy.typing.NDArray[numpy.int32]: ...
    @property
    def episode(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def headings(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def loads(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def rejected(self) -> numpy.typing.NDArray[numpy.uint32]: ...
    @property
    def shelf_cells(self) -> numpy.typing.NDArray[numpy.uint16]: ...
    @property
    def shelf_since(self) -> numpy.typing.NDArray[numpy.uint32]: ...

def compiler() -> str:
    """
    Compiler, version and options of this module.
    """

RULES_VERSION: int = 1
