"""
Random numbers, robot marks and distances of the native engine, for the parts written in Python.
"""

from __future__ import annotations
import numpy
import numpy.typing
import typing

__all__: list[str] = ["compiler", "distances", "draw", "marks", "philox4x64", "vocabulary"]

def compiler() -> str:
    """
    Compiler, version and options of this module.
    """

def distances(
    flags: numpy.typing.NDArray[numpy.uint8],
    goal: tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex],
    *,
    loaded: bool,
    turns: bool = True,
    resting: numpy.typing.NDArray[numpy.bool_] | None = None,
) -> numpy.typing.NDArray[numpy.uint16]:
    """
    [height, width, 4]: the tables of `Simulator.distances`, for whoever has a map and no simulator.
    """

def draw(
    seed: typing.SupportsInt | typing.SupportsIndex,
    env: numpy.typing.NDArray[numpy.uint64],
    episode: numpy.typing.NDArray[numpy.uint64],
    step: numpy.typing.NDArray[numpy.uint64],
    use: typing.SupportsInt | typing.SupportsIndex,
    count: typing.SupportsInt | typing.SupportsIndex,
) -> numpy.typing.NDArray[numpy.uint64]:
    """
    [E, count]: one 64-bit draw per warehouse and index. `use` is a `contracts.grid.Use`.
    """

def marks(
    seed: typing.SupportsInt | typing.SupportsIndex,
    env: numpy.typing.NDArray[numpy.uint64],
    episode: numpy.typing.NDArray[numpy.uint64],
    robots: typing.SupportsInt | typing.SupportsIndex,
) -> numpy.typing.NDArray[numpy.uint8]:
    """
    [E, robots]: the number from 1 to 255 that each robot shows during the episode, never one twice.
    """

def philox4x64(
    counter: tuple[
        typing.SupportsInt | typing.SupportsIndex,
        typing.SupportsInt | typing.SupportsIndex,
        typing.SupportsInt | typing.SupportsIndex,
        typing.SupportsInt | typing.SupportsIndex,
    ],
    key: tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex],
) -> tuple[int, int, int, int]:
    """
    One block of Philox4x64-10.
    """

def vocabulary() -> dict[str, int]:
    """
    Numbers of grid.hpp and random.hpp by name, to compare them with grid.py.
    """
