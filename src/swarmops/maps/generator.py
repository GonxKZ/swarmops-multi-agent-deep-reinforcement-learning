"""Two ways to write a floor plan: a drawing, or the few numbers that the rows of blocks of a warehouse take."""

import hashlib
from collections.abc import Callable, Iterable, Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, NonNegativeInt

from swarmops.contracts.config import Seed, Strict
from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap


def shuffled[T](items: Iterable[T], *, key: Callable[[T], str]) -> list[T]:
    """In the order of the hash of their texts: `random` does not promise the same one in every version of Python."""
    return sorted(items, key=lambda item: hashlib.sha256(key(item).encode()).digest())


class DrawnPlan(Strict):
    rows: Annotated[tuple[str, ...], Field(min_length=1)]  # top row first, with the marks of `contracts.maps.LEGEND`
    seconds_per_step: float = 5.0  # `WarehouseMap` knows its limits

    def build(self, name: str) -> WarehouseMap:
        return WarehouseMap.from_rows(name, self.rows, self.seconds_per_step)


class BlockPlan(Strict):
    """Blocks two shelves wide, with an aisle all around, and the stations in the middle of one more row at the bottom.

    The maps of RWARE 2.0.0 are some of these: `heights` is always 8 there, and there is always a `gap`.
    """

    columns: Annotated[int, Field(ge=2, le=7)]  # of blocks
    heights: Annotated[tuple[Annotated[int, Field(ge=2, le=8)], ...], Field(min_length=1, max_length=4)]  # top first
    aisle: Literal[1, 2] = 1  # cells between two columns of blocks; between two rows there is always one
    stations: Annotated[int, Field(ge=2, le=4)] = 2  # on each side
    two_sided: bool = False  # another row of stations at the top
    gap: bool = False  # leave out the middle block of the row nearest to the stations: room to wait in front of them
    chargers: NonNegativeInt = 0  # in the rows of the stations, from the corners inwards
    missing: NonNegativeInt = 0  # blocks left out
    pillars: NonNegativeInt = 0  # walls of one cell in the aisles
    seed: Seed = 0  # which blocks are missing, and where the pillars are

    @property
    def group(self) -> tuple[int, int]:
        """Columns and rows of blocks. The sets of plans are drawn by groups."""
        return self.columns, len(self.heights)

    @property
    def shape(self) -> tuple[int, int]:
        """Height and width of the floor."""
        sides = 2 if self.two_sided else 1
        return sum(self.heights) + len(self.heights) + 1 + sides, 2 * self.columns + (self.columns + 1) * self.aisle

    def build(self, name: str) -> WarehouseMap:
        flags = np.zeros(self.shape, np.uint8)
        for top, left, height in self._blocks(name):
            flags[top : top + height, left : left + 2] = Cell.STORAGE

        width, edges = self.shape[1], (-1, 0) if self.two_sided else (-1,)  # the bottom row first
        first = (width - self.stations) // 2
        for edge in edges:
            flags[edge, first : first + self.stations] = Cell.STATION
        beside = [(edge, column) for edge in edges for column in range(width) if flags[edge, column] == 0]
        if self.chargers > len(beside):
            raise ValueError(
                f"map {name!r}: {self.chargers} chargers do not fit in {len(beside)} cells beside the stations"
            )
        for cell in sorted(beside, key=lambda cell: min(cell[1], width - 1 - cell[1]))[: self.chargers]:
            flags[cell] = Cell.CHARGER

        aisles: list[list[int]] = np.argwhere(flags == 0).tolist()
        if self.pillars > len(aisles):
            raise ValueError(f"map {name!r}: {self.pillars} pillars do not fit in {len(aisles)} cells of aisle")
        for row, column in shuffled(aisles, key=self._salted)[: self.pillars]:
            flags[row, column] = Cell.WALL
        return WarehouseMap(name, flags)

    def _blocks(self, name: str) -> list[tuple[int, int, int]]:
        """Top, left and height of each one."""
        if self.gap and self.columns % 2 == 0:
            raise ValueError(f"map {name!r}: only an odd number of columns has one in the middle to leave a gap in")
        blocks, top, last = list[tuple[int, int, int]](), 2 if self.two_sided else 1, len(self.heights) - 1
        for number, height in enumerate(self.heights):
            near = number == last or (self.two_sided and number == 0)  # to the stations
            for column in range(self.columns):
                if not (self.gap and near and column == self.columns // 2):
                    blocks.append((top, self.aisle + column * (2 + self.aisle), height))
            top += height + 1
        if self.missing >= len(blocks):
            raise ValueError(
                f"map {name!r}: {self.missing} missing blocks out of {len(blocks)} blocks leave no shelves"
            )
        return shuffled(blocks, key=self._salted)[self.missing :]

    def _salted(self, place: Sequence[int]) -> str:
        return f"{self.seed} {list(place)}"
