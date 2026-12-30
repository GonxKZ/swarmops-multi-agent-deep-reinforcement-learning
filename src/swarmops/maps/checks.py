"""What a plan has to fulfil, whoever drew it."""

from collections.abc import Sequence
from typing import Final

import numpy as np

from swarmops import _core
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.maps import WarehouseMap

_KINDS: Final = {Cell(0): "aisle", Cell.STORAGE: "shelf", Cell.STATION: "station", Cell.CHARGER: "charger"}


def check_plan(floor: WarehouseMap) -> None:
    """A `ValueError` that says why, unless a robot with a shelf can go from any cell to any station.

    It goes around all the other shelves, so whatever it takes to a station it can also take back. No cell is left out,
    because a robot can start the episode in any of them.
    """
    flags = floor.flags
    aisle = np.pad((flags & (Cell.WALL | Cell.STORAGE)) == 0, 1)
    beside = aisle[:-2, 1:-1] | aisle[2:, 1:-1] | aisle[1:-1, :-2] | aisle[1:-1, 2:]
    if shut := np.argwhere((flags == Cell.STORAGE) & ~beside).tolist():
        raise ValueError(f"map {floor.name!r}: the shelf in {_place(shut[0])} touches no aisle")

    station = tuple(np.argwhere(flags == Cell.STATION)[0].tolist())  # the ways go both ways, so one stands for all
    try:
        left = _core.distances(flags, station, loaded=True, turns=False).min(axis=2)
    except ValueError as error:  # there are more cells than numbers for them
        raise ValueError(f"map {floor.name!r}: {error}") from error
    if lost := np.argwhere((left == NONE) & (flags != Cell.WALL)).tolist():
        kind = _KINDS[Cell(flags[*lost[0]])]
        raise ValueError(
            f"map {floor.name!r}: a robot with a shelf does not get from the {kind} in {_place(lost[0])} to the station"
            f" in {_place(station)}"
        )


def _place(cell: Sequence[int]) -> str:
    return "row {}, column {}".format(*cell)


def skeleton(floor: WarehouseMap) -> tuple[tuple[int, ...], bytes]:
    """The shelves, the walls and the aisles: the same for all that a plan looks like when it is turned or in a mirror.

    Stations and chargers count as cells of aisle. With one more station it is nearly the same plan, and whoever has
    learnt one by heart knows the other.
    """
    flags = floor.flags & (Cell.WALL | Cell.STORAGE)
    ways = [np.rot90(side, turns) for side in (flags, np.fliplr(flags)) for turns in range(4)]
    return min((way.shape, way.tobytes()) for way in ways)
