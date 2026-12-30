"""Columns of a recorded episode: one list per robot, with its first value and then what changes in each step.

A robot that stands still, or that goes straight on, repeats the same number, and compression makes it nearly nothing.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.grid import NONE
from swarmops.contracts.replay import Series
from swarmops.contracts.simulation import Layout


def differences(values: NDArray[Any]) -> Series:
    """Out of [T, A], as a trace keeps them."""
    return tuple(tuple(row) for row in np.diff(values.T.astype(np.int64), axis=1, prepend=0).tolist())


def values(name: str, series: Series, robots: int, count: int) -> NDArray[np.int64]:
    """[A, count], or a `ValueError` if the column does not have as many."""
    if len(series) != robots:
        raise ValueError(f"columns.{name}: it is about {len(series)} robots, and the episode has {robots}")
    for robot, row in enumerate(series):
        if len(row) != count:
            raise ValueError(f"columns.{name}: robot {robot} has {len(row)} values, and they should be {count}")
    try:
        return np.array(series, np.int64).cumsum(axis=1)
    except OverflowError as error:
        raise ValueError(f"columns.{name}: a number does not fit in 64 bits") from error


def on_the_plan(cells: NDArray[np.uint16], layout: Layout, width: int) -> NDArray[np.int64]:
    """`row * width + column`, out of numbers that also count a border and the widest map of the batch."""
    rows, columns = np.divmod(cells.astype(np.int64), layout.stride)
    return np.where(cells == NONE, -1, (rows - layout.border) * width + columns - layout.border)


def or_none(numbers: NDArray[np.uint16]) -> NDArray[np.int64]:
    """The simulator says none with its largest number, and a file, with -1."""
    return np.where(numbers == NONE, -1, numbers.astype(np.int64))
