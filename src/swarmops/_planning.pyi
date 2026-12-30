"""
Planners that move the robots of many warehouses at once.
"""

from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing

__all__: list[str] = ["Team", "compiler"]

class Team:
    """
    One planner for a batch of warehouses, with what it remembers of each one.
    """
    def __init__(
        self,
        *,
        maps: list[numpy.typing.NDArray[numpy.uint8]],
        layout: tuple[
            typing.SupportsInt | typing.SupportsIndex,
            typing.SupportsInt | typing.SupportsIndex,
            typing.SupportsInt | typing.SupportsIndex,
        ],
        map_of: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
        robots: typing.SupportsInt | typing.SupportsIndex,
        following: bool,
        lift_steps: typing.SupportsInt | typing.SupportsIndex,
        service_steps: typing.SupportsInt | typing.SupportsIndex,
        costs: tuple[
            typing.SupportsInt | typing.SupportsIndex,
            typing.SupportsInt | typing.SupportsIndex,
            typing.SupportsInt | typing.SupportsIndex,
            typing.SupportsInt | typing.SupportsIndex,
        ],
        seed: typing.SupportsInt | typing.SupportsIndex,
        first_env: typing.SupportsInt | typing.SupportsIndex,
        threads: typing.SupportsInt | typing.SupportsIndex,
        method: str,
        window: typing.SupportsInt | typing.SupportsIndex = 10,
        reserve: typing.SupportsInt | typing.SupportsIndex = 3,
        inherits: bool = True,
        horizon: typing.SupportsInt | typing.SupportsIndex = 256,
        nodes: typing.SupportsInt | typing.SupportsIndex = 100000,
    ) -> None:
        """
        `maps` are flags, [height, width], and `map_of` says which one each warehouse plays. `layout` is height, width and border; `costs`, the energy of advancing, of advancing loaded, of a turn and of lifting.
        """
    def act(
        self,
        episode: numpy.typing.NDArray[numpy.uint32],
        step: numpy.typing.NDArray[numpy.uint32],
        cells: numpy.typing.NDArray[numpy.uint16],
        headings: numpy.typing.NDArray[numpy.uint16],
        loads: numpy.typing.NDArray[numpy.uint16],
        busy: numpy.typing.NDArray[numpy.uint16],
        energy: numpy.typing.NDArray[numpy.int32],
        codes: numpy.typing.NDArray[numpy.uint16],
        tasks: numpy.typing.NDArray[numpy.uint8],
        goals: numpy.typing.NDArray[numpy.uint16],
        actions: numpy.typing.NDArray[numpy.uint8],
    ) -> None:
        """
        Write an action for each robot, [envs, robots], from the arrays of `StateView` and of `Goals`.
        """
    def choose(
        self,
        episode: numpy.typing.NDArray[numpy.uint32],
        step: numpy.typing.NDArray[numpy.uint32],
        cells: numpy.typing.NDArray[numpy.uint16],
        headings: numpy.typing.NDArray[numpy.uint16],
        loads: numpy.typing.NDArray[numpy.uint16],
        busy: numpy.typing.NDArray[numpy.uint16],
        energy: numpy.typing.NDArray[numpy.int32],
        codes: numpy.typing.NDArray[numpy.uint16],
        scores: numpy.typing.NDArray[numpy.float64],
        actions: numpy.typing.NDArray[numpy.uint8],
    ) -> None:
        """
        Priority inheritance with the scores of somebody else, [envs, robots, 5], the higher the better.
        """
    def notes(self, env: typing.SupportsInt | typing.SupportsIndex) -> tuple[int, int, int]:
        """
        Of its current episode: plans not found, steps that priority inheritance decided and nodes opened.
        """
    def reset(self, mask: numpy.typing.NDArray[numpy.bool_] | None = None) -> None:
        """
        Forget the episode of the marked warehouses, or of all.
        """

def compiler() -> str:
    """
    Compiler, version and options of this module.
    """
