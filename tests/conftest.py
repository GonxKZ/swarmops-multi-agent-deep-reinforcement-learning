"""Floor plans for every test: the four of RWARE, read from its package, and some small ones drawn by hand."""

import pytest
from published import floor_plan

from swarmops.contracts.maps import WarehouseMap

DRAWN = {
    "open": ("..........", ".XX....XX.", ".XX....XX.", "..........", "....GG...."),
    "walls": ("G.#XX", "..#..", "..C..", "XX#.G"),
    "corridor": ("X.....", "#####.", "G....."),  # one cell wide: two robots cannot pass each other
    "crowded": (".X.X.", "..X..", "G.X.G", ".X.X.", "....."),
}


@pytest.fixture(scope="session")
def rware_maps() -> dict[str, WarehouseMap]:
    """By size: tiny, small, medium and large."""
    return {size: floor_plan(size) for size in ("tiny", "small", "medium", "large")}


@pytest.fixture(scope="session")
def drawn_maps() -> dict[str, WarehouseMap]:
    return {name: WarehouseMap.from_rows(name, rows) for name, rows in DRAWN.items()}
