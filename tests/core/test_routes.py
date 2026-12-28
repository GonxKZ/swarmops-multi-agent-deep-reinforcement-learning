"""NetworkX answers the same question over a graph drawn from the rules: it is the arbiter of the distances."""

import networkx as nx
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray
from strategies import floors

from swarmops import _core
from swarmops.contracts.grid import NONE, Cell, Heading
from swarmops.contracts.maps import WarehouseMap

AHEAD = {Heading.NORTH: (-1, 0), Heading.EAST: (0, 1), Heading.SOUTH: (1, 0), Heading.WEST: (0, -1)}

type Position = tuple[int, int]


def with_networkx(
    floor: WarehouseMap, goal: Position, resting: NDArray[np.bool_] | None, *, turns: bool
) -> NDArray[np.uint16]:
    """One node per cell and heading, one edge per action, and backwards: from where it leads to where it is taken.

    `resting` is None for an empty robot.
    """
    height, width = floor.flags.shape
    free = {(r, c) for r in range(height) for c in range(width) if floor.flags[r, c] != Cell.WALL}
    arrived = ((-1, -1), 0)
    graph: nx.DiGraph[tuple[Position, int]] = nx.DiGraph()
    graph.add_node(arrived)
    graph.add_edges_from((arrived, (goal, heading)) for heading in Heading if goal in free)
    for cell in free:
        for heading, (down, right) in AHEAD.items():
            if turns:
                graph.add_edge((cell, (heading + 1) % 4), (cell, heading))
                graph.add_edge((cell, (heading + 3) % 4), (cell, heading))
            ahead = (cell[0] + down, cell[1] + right)
            if ahead in free and (resting is None or not resting[ahead] or ahead == goal):
                sides = [heading] if turns else list(Heading)  # without turns, every heading is as good as another
                graph.add_edges_from(((ahead, after), (cell, before)) for after in sides for before in sides)
    steps = np.full((height, width, 4), NONE, np.uint16)
    lengths = nx.single_source_shortest_path_length(graph, arrived)
    del lengths[arrived]
    for ((row, column), heading), length in lengths.items():
        steps[row, column, heading] = length - 1
    return steps


@given(data=st.data(), floor=floors(), loaded=st.booleans(), turns=st.booleans())
def test_distances_are_those_of_networkx(
    data: st.DataObject, floor: WarehouseMap, *, loaded: bool, turns: bool
) -> None:
    height, width = floor.flags.shape
    goal = data.draw(st.tuples(st.integers(0, height - 1), st.integers(0, width - 1)))
    shelves: NDArray[np.bool_] = floor.flags == Cell.STORAGE
    expected = with_networkx(floor, goal, shelves if loaded else None, turns=turns)
    np.testing.assert_array_equal(_core.distances(floor.flags, goal, loaded=loaded, turns=turns), expected)

    resting = np.array(data.draw(st.lists(st.booleans(), min_size=shelves.size, max_size=shelves.size)))
    resting = resting.reshape(shelves.shape)
    expected = with_networkx(floor, goal, resting if loaded else None, turns=turns)
    given_shelves = _core.distances(floor.flags, goal, loaded=loaded, turns=turns, resting=resting)
    np.testing.assert_array_equal(given_shelves, expected)


def test_what_is_not_a_warehouse_is_rejected() -> None:
    flags = WarehouseMap.from_rows("small", ["X.G"]).flags
    with pytest.raises(ValueError, match="outside the map"):
        _core.distances(flags, (0, 3), loaded=False)
    with pytest.raises(ValueError, match="outside the map"):
        _core.distances(flags, (-1, 0), loaded=False)
    with pytest.raises(ValueError, match="rows and columns"):
        _core.distances(flags[0], (0, 0), loaded=False)
    with pytest.raises(ValueError, match="one mark per cell"):
        _core.distances(flags, (0, 0), loaded=True, resting=np.zeros((3, 1), np.bool_))
    with pytest.raises(ValueError, match="station"):
        _core.distances(np.array([[Cell.STORAGE]], np.uint8), (0, 0), loaded=False)
    with pytest.raises(TypeError):
        _core.distances(flags.astype(np.uint16), (0, 0), loaded=False)  # pyright: ignore[reportArgumentType]
