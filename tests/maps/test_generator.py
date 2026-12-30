"""Floor plans out of a few numbers. Those of RWARE come from its own package, and the rest are drawn here by hand."""

from typing import Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.maps.generator import BlockPlan, DrawnPlan


@pytest.mark.parametrize(
    ("size", "columns", "rows"), [("tiny", 3, 1), ("small", 3, 2), ("medium", 5, 2), ("large", 5, 3)]
)
def test_the_maps_of_rware_come_out_cell_by_cell(
    rware_maps: dict[str, WarehouseMap], size: str, columns: int, rows: int
) -> None:
    plan = BlockPlan(columns=columns, heights=(8,) * rows, gap=True)
    assert plan.build(size).rows == rware_maps[size].rows


@pytest.mark.parametrize(
    ("plan", "rows"),
    [
        (
            BlockPlan(columns=2, heights=(2, 3)),
            (
                ".......",
                ".XX.XX.",
                ".XX.XX.",
                ".......",
                ".XX.XX.",
                ".XX.XX.",
                ".XX.XX.",
                ".......",
                "..GG...",
            ),
        ),
        (
            BlockPlan(columns=2, heights=(2,), aisle=2, stations=3, two_sided=True, chargers=5),
            (
                "C..GGG...C",
                "..........",
                "..XX..XX..",
                "..XX..XX..",
                "..........",
                "CC.GGG...C",
            ),
        ),
        (
            BlockPlan(columns=3, heights=(2, 2, 2), stations=4, two_sided=True, gap=True),
            (
                "...GGGG...",
                "..........",
                ".XX....XX.",
                ".XX....XX.",
                "..........",
                ".XX.XX.XX.",
                ".XX.XX.XX.",
                "..........",
                ".XX....XX.",
                ".XX....XX.",
                "..........",
                "...GGGG...",
            ),
        ),
    ],
)
def test_each_number_does_what_it_says(plan: BlockPlan, rows: tuple[str, ...]) -> None:
    assert plan.build("drawn").rows == rows


def test_missing_blocks_and_pillars_take_the_place_of_shelves_and_aisles() -> None:
    whole = BlockPlan(columns=3, heights=(2, 4)).build("whole")
    broken = BlockPlan(columns=3, heights=(2, 4), missing=2, pillars=3).build("broken")
    changed = whole.flags != broken.flags
    assert set(broken.flags[changed].tolist()) == {0, int(Cell.WALL)}
    assert int((broken.flags == Cell.WALL).sum()) == 3
    gone = (whole.flags == Cell.STORAGE) & (broken.flags != Cell.STORAGE)
    assert int(gone.sum()) in {2 * (2 + 2), 2 * (2 + 4), 2 * (4 + 4)}  # two whole blocks, two shelves wide
    assert (broken.flags == Cell.STATION).tolist() == (whole.flags == Cell.STATION).tolist()


def test_the_seed_decides_what_the_numbers_leave_open() -> None:
    def drawn(seed: int) -> tuple[str, ...]:
        return BlockPlan(columns=4, heights=(3, 3, 3), missing=2, pillars=2, seed=seed).build("any").rows

    assert drawn(0) == drawn(0)
    assert len({drawn(seed) for seed in range(20)}) > 10


@pytest.mark.parametrize(
    ("plan", "reason"),
    [
        (BlockPlan(columns=4, heights=(3,), gap=True), "odd number of columns"),
        (BlockPlan(columns=3, heights=(3,), gap=True, missing=2), "2 blocks"),
        (BlockPlan(columns=2, heights=(3, 3), missing=4), "4 blocks"),
        (BlockPlan(columns=2, heights=(3,), stations=4, chargers=4), "3 cells"),
        (BlockPlan(columns=2, heights=(2,), pillars=10**9), "pillars"),
    ],
)
def test_what_does_not_fit_is_explained(plan: BlockPlan, reason: str) -> None:
    with pytest.raises(ValueError, match=rf"map 'odd'.*{reason}"):
        plan.build("odd")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("columns", 1),
        ("columns", 8),
        ("heights", ()),
        ("heights", (3, 3, 3, 3, 3)),
        ("heights", (1,)),
        ("heights", (3, 9)),
        ("aisle", 0),
        ("aisle", 3),
        ("stations", 1),
        ("stations", 5),
        ("chargers", -1),
        ("missing", -1),
        ("pillars", -1),
        ("seed", -1),
        ("colums", 3),
    ],
)
def test_a_number_out_of_range_is_not_a_plan(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        BlockPlan.model_validate({"columns": 3, "heights": (3,)} | {field: value})


def test_a_drawn_plan_is_what_it_shows() -> None:
    floor = DrawnPlan(rows=("X.", ".G"), seconds_per_step=2.5).build("small")
    assert (floor.name, floor.rows, floor.seconds_per_step) == ("small", ("X.", ".G"), 2.5)


@settings(deadline=None)
@given(
    columns=st.integers(2, 7),
    heights=st.lists(st.integers(2, 8), min_size=1, max_size=4),
    aisle=st.sampled_from([1, 2]),
    stations=st.integers(2, 4),
    two_sided=st.booleans(),
)
def test_every_plain_plan_has_the_size_that_its_numbers_say(
    *, columns: int, heights: list[int], aisle: Literal[1, 2], stations: int, two_sided: bool
) -> None:
    plan = BlockPlan(columns=columns, heights=tuple(heights), aisle=aisle, stations=stations, two_sided=two_sided)
    floor = plan.build("plain")
    assert floor.flags.shape == plan.shape
    assert int((floor.flags == Cell.STORAGE).sum()) == 2 * columns * sum(heights)
    assert int((floor.flags == Cell.STATION).sum()) == stations * (2 if two_sided else 1)
    assert plan.group == (columns, len(heights))
