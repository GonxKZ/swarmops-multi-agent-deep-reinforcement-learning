"""A floor plan. The engine, the planners, the policies and the viewer read the same one."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Self

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.grid import Cell

LEGEND: Final = {
    ".": Cell(0),
    "#": Cell.WALL,
    "X": Cell.STORAGE,
    "G": Cell.STATION,
    "C": Cell.CHARGER,
}


@dataclass(frozen=True, slots=True, eq=False)
class WarehouseMap:
    """`flags[row, column]` holds one mark per cell. Every storage cell starts the episode with a shelf."""

    name: str
    flags: NDArray[np.uint8]
    seconds_per_step: float = 5.0  # an assumption, taken from the code of TA-RWARE; it only scales orders per hour

    def __post_init__(self) -> None:
        if self.flags.ndim != 2 or not np.isin(self.flags, [int(c) for c in LEGEND.values()]).all():
            raise ValueError(f"map {self.name!r}: every cell takes one mark out of {''.join(LEGEND)}")
        if not (self.flags == Cell.STORAGE).any() or not (self.flags == Cell.STATION).any():
            raise ValueError(f"map {self.name!r}: it needs storage cells and at least one station")
        if not 0.001 <= self.seconds_per_step <= 3600:  # orders per hour are divided by it; this refuses a NaN too
            raise ValueError(
                f"map {self.name!r}: seconds_per_step goes from 0.001 to 3600, and here it is {self.seconds_per_step}"
            )
        flags = np.array(self.flags, np.uint8, order="C")  # a copy: the caller keeps its array, and we our word
        flags.setflags(write=False)
        object.__setattr__(self, "flags", flags)

    @classmethod
    def from_rows(cls, name: str, rows: Sequence[str], seconds_per_step: float = 5.0) -> Self:
        """Build a map from its drawing, top row first."""
        if len({len(row) for row in rows}) != 1 or not set("".join(rows)) <= set(LEGEND):
            raise ValueError(f"map {name!r}: rows of different length or unknown marks")
        return cls(name, np.array([[LEGEND[c] for c in row] for row in rows], dtype=np.uint8), seconds_per_step)

    @property
    def rows(self) -> tuple[str, ...]:
        """The drawing, top row first."""
        marks = {int(flag): mark for mark, flag in LEGEND.items()}
        return tuple("".join(marks[int(c)] for c in row) for row in self.flags)

    @property
    def aisle_cells(self) -> int:
        """Cells where a loaded robot can always stand. Densities are robots per aisle cell."""
        return int(((self.flags & (Cell.WALL | Cell.STORAGE)) == 0).sum())

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the drawing. The name and the duration of a step do not count."""
        return hashlib.sha256("\n".join(self.rows).encode()).hexdigest()
