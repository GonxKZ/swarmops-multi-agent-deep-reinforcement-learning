"""A floor plan as the metrics see it: its zones, and how to get from any cell to a goal."""

from functools import cached_property, lru_cache
from typing import Any, Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from swarmops import _core
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Layout

NOWHERE: Final = 0  # a corner of the border: the goal of a robot that does not have any


class _Route(NamedTuple):
    left: NDArray[np.int32]  # [cells] cells left to the goal, without counting turns; NONE if there is no way
    ways: NDArray[np.uint8]  # [cells] bit k: the neighbour in direction k is one cell nearer


class Ground:
    """The map with a border of walls around it, so that every cell has four neighbours, and all its cells in a row.

    A cell of a trace has another number, which depends on the size of the other maps that were played with it.
    """

    def __init__(self, flags: NDArray[np.uint8]) -> None:
        self._plan = flags
        self._marks = np.pad(flags, 1, constant_values=Cell.WALL).ravel()
        self._stride = flags.shape[1] + 2
        self._routes: dict[int, _Route] = {}
        self.size = len(self._marks)
        self.around = np.array([-self._stride, 1, self._stride, -1])  # what to add to a cell, by heading

    def places(self, cells: NDArray[np.uint16], layout: Layout) -> NDArray[np.intp]:
        """The cells of a trace with the numbers of this map; NOWHERE for NONE."""
        rows, columns = np.divmod(cells.astype(np.intp), layout.stride)
        places = (rows - layout.border + 1) * self._stride + columns - layout.border + 1
        return np.where(cells == NONE, NOWHERE, places)

    def routes(
        self, places: NDArray[np.intp], goals: NDArray[np.intp], loaded: NDArray[np.bool_]
    ) -> tuple[NDArray[np.int32], NDArray[np.uint8]]:
        """Of each robot, the cells left to its goal, and which of its neighbours are nearer: bit k for direction k.

        One with a shelf goes around all the storage cells but its goal, as if every other shelf were in its place.
        """
        asked = 2 * goals + loaded
        used = np.flatnonzero(np.bincount(asked.ravel(), minlength=2 * self.size))
        rows = np.zeros(2 * self.size, np.intp)
        rows[used] = np.arange(len(used))
        routes = [self._route(code) for code in used.tolist()]
        chosen = rows[asked], places
        return np.stack([route.left for route in routes])[chosen], np.stack([route.ways for route in routes])[chosen]

    @cached_property
    def zones(self) -> dict[str, NDArray[np.bool_]]:
        """[cells] each: where a robot can stand, the aisles in which two cannot pass each other, and the surroundings
        of the stations, with the stations themselves."""
        stands = self._marks != Cell.WALL
        closed = ~stands | (self._marks == Cell.STORAGE)
        north, east, south, west = (np.roll(closed, -step) for step in self.around)
        stations = self._marks == Cell.STATION
        beside = np.any([np.roll(stations, step) for step in self.around], axis=0)
        return {
            "all": stands,
            "aisles": ~closed & ((north & south) | (east & west)),
            "stations": stands & (stations | beside),
        }

    @cached_property
    def round_trip(self) -> float | None:
        """Actions from the nearest station to a shelf and back, on average over the shelves that have a way."""
        shelves = self._plan == Cell.STORAGE
        stations: list[list[int]] = np.argwhere(self._plan == Cell.STATION).tolist()
        steps = [_core.distances(self._plan, (row, column), loaded=True)[shelves] for row, column in stations]
        nearest = np.min(steps, axis=(0, 2))
        reachable = nearest[nearest != NONE]
        return 2 * float(reachable.mean()) if len(reachable) else None

    def _route(self, code: int) -> _Route:
        if code not in self._routes:
            goal, loaded = divmod(code, 2)
            left = np.full(self.size, NONE, np.int32)
            if goal != NOWHERE:
                row, column = divmod(goal, self._stride)
                steps = _core.distances(self._plan, (row - 1, column - 1), loaded=bool(loaded), turns=False)
                left[:] = np.pad(steps[..., 0], 1, constant_values=NONE).ravel()
            entered = left.copy()
            if loaded:
                entered[self._marks == Cell.STORAGE] = NONE
                entered[goal] = left[goal]
            nearer: list[NDArray[Any]] = [np.roll(entered, -step) + 1 == left for step in self.around]
            ways = np.packbits(nearer, axis=0, bitorder="little")[0]
            self._routes[code] = _Route(left, ways)
        return self._routes[code]


def ground(floor: WarehouseMap) -> Ground:
    """That of this map, with the routes that have been worked out before."""
    return _ground(floor.flags.tobytes(), floor.flags.shape[1])


@lru_cache(maxsize=128)
def _ground(marks: bytes, width: int) -> Ground:
    return Ground(np.frombuffer(marks, np.uint8).reshape(-1, width))
