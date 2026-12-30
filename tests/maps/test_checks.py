"""What makes a plan playable, and what makes two of them the same one. The judge is NetworkX, that knows no robots."""

import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from strategies import floors

from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.maps.checks import check_plan, skeleton
from swarmops.maps.generator import BlockPlan


@st.composite
def plans(draw: st.DrawFn) -> BlockPlan:
    """With so many pillars that the aisles break now and then."""
    return BlockPlan(
        columns=draw(st.integers(2, 4)),
        heights=tuple(draw(st.lists(st.integers(2, 4), min_size=1, max_size=3))),
        aisle=draw(st.sampled_from([1, 2])),
        stations=draw(st.integers(2, 3)),
        two_sided=draw(st.booleans()),
        chargers=draw(st.integers(0, 2)),
        missing=draw(st.integers(0, 1)),
        pillars=draw(st.integers(0, 8)),
        seed=draw(st.integers(0, 2**32)),
    )


def playable(floor: WarehouseMap) -> bool:
    """A robot takes any shelf to any station and back with all the others in place, and nobody starts locked in."""
    marks = {(r, c): Cell(mark) for r, row in enumerate(floor.flags.tolist()) for c, mark in enumerate(row)}
    whole: nx.Graph[tuple[int, int]] = nx.Graph()
    whole.add_nodes_from(marks)
    whole.add_edges_from((cell, beside) for cell in marks for beside in _after(cell) if beside in marks)
    shelves = {cell for cell, mark in marks.items() if mark == Cell.STORAGE}
    stations = {cell for cell, mark in marks.items() if mark == Cell.STATION}
    aisles = {cell for cell, mark in marks.items() if mark not in {Cell.STORAGE, Cell.WALL}}
    # The graph has no directions: the way there is also the way back
    trips = all(stations <= nx.node_connected_component(whole.subgraph(aisles | {shelf}), shelf) for shelf in shelves)
    return trips and nx.is_connected(whole.subgraph(aisles))


def _after(cell: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """The next one to the right and the next one below. A graph without directions needs no more."""
    row, column = cell
    return (row, column + 1), (row + 1, column)


def accepted(floor: WarehouseMap) -> bool:
    try:
        check_plan(floor)
    except ValueError:
        return False
    return True


@settings(deadline=None)
@given(plans())
def test_a_generated_plan_is_accepted_when_it_can_be_played(plan: BlockPlan) -> None:
    floor = plan.build("any")
    assert accepted(floor) == playable(floor)


@settings(deadline=None)
@given(floors())
def test_so_is_any_other_plan(floor: WarehouseMap) -> None:
    assert accepted(floor) == playable(floor)


@settings(deadline=None)
@given(plans().filter(lambda plan: plan.pillars == 0))
def test_without_pillars_nobody_is_ever_locked_in(plan: BlockPlan) -> None:
    check_plan(plan.build("plain"))


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ((".....", ".XXX.", ".XXX.", ".XXX.", "..GG."), "the shelf in row 2, column 2 touches no aisle"),
        (("X#..", "#...", "..GG"), "the shelf in row 0, column 0 touches no aisle"),
        ((".XX.", "....", "G.##", "..#G"), "from the station in row 3, column 3 to the station in row 2, column 0"),
        ((".XX.", "....", "##..", "G#.G"), "to the station in row 3, column 0"),
        (("C#.X", "##..", "..G."), "from the charger in row 0, column 0"),
        ((".XX.", ".GG.", "####", "...."), "from the aisle in row 3, column 0"),
        # The shelf of the second row touches an aisle, but it is only this one
        ((".#.X", "X#..", "#.G."), "from the aisle in row 0, column 0"),
    ],
)
def test_a_broken_plan_is_refused_with_the_reason(rows: tuple[str, ...], reason: str) -> None:
    with pytest.raises(ValueError, match=rf"^map 'broken'.*{reason}"):
        check_plan(WarehouseMap.from_rows("broken", rows))


@pytest.mark.parametrize("shape", [(1, 70_000), (300, 300)])
def test_a_plan_with_more_cells_than_numbers_says_which_one_it_is(shape: tuple[int, int]) -> None:
    flags = np.zeros(shape, np.uint8)
    flags[0, :3] = Cell.STORAGE, 0, Cell.STATION
    with pytest.raises(ValueError, match=r"^map 'vast': .*(too large|16 bits)"):
        check_plan(WarehouseMap("vast", flags))


def turned(flags: NDArray[np.uint8]) -> list[NDArray[np.uint8]]:
    """The eight ways to look at a plan."""
    return [np.rot90(side, turns) for side in (flags, np.fliplr(flags)) for turns in range(4)]


@settings(deadline=None)
@given(floors())
def test_a_plan_keeps_its_skeleton_when_it_is_turned_and_in_a_mirror(floor: WarehouseMap) -> None:
    assert {skeleton(WarehouseMap("turned", flags)) for flags in turned(floor.flags)} == {skeleton(floor)}


@settings(deadline=None)
@given(floors(largest=3), floors(largest=3))
def test_two_plans_have_the_same_skeleton_only_in_that_case(one: WarehouseMap, other: WarehouseMap) -> None:
    """Small ones, so that now and then they do."""
    bare, wanted = (
        np.where(np.isin(floor.flags, [Cell.STATION, Cell.CHARGER]), 0, floor.flags) for floor in (one, other)
    )
    assert (skeleton(one) == skeleton(other)) == any(np.array_equal(way, wanted) for way in turned(bare))


def test_neither_a_station_nor_a_charger_makes_another_skeleton() -> None:
    """Otherwise a plan of the training could come back in a test with one more station."""
    plans = [BlockPlan(columns=2, heights=(3, 4), stations=n, chargers=c) for n in (2, 3, 4) for c in (0, 2)]
    built = [plan.build("any") for plan in plans]
    assert len({floor.fingerprint for floor in built}) == 6
    assert len({skeleton(floor) for floor in built}) == 1
    assert skeleton(BlockPlan(columns=2, heights=(4, 3)).build("any")) != skeleton(built[0])
