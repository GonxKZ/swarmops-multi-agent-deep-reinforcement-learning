"""Random warehouses for the property tests."""

from hypothesis import strategies as st

from swarmops.contracts.maps import WarehouseMap


@st.composite
def floors(draw: st.DrawFn, *, largest: int = 7, marks: str = "...#XXGC") -> WarehouseMap:
    """Any map that is a warehouse: it does not promise a way between two cells."""
    height, width = draw(st.integers(1, largest)), draw(st.integers(2, largest))
    drawing = list(draw(st.text(marks, min_size=height * width, max_size=height * width)))
    shelf, station = draw(st.lists(st.integers(0, len(drawing) - 1), min_size=2, max_size=2, unique=True))
    drawing[shelf], drawing[station] = "X", "G"
    return WarehouseMap.from_rows("random", ["".join(drawing[r * width : (r + 1) * width]) for r in range(height)])
