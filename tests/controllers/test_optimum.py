"""Small teams, each robot with a cell to go to, against the best that anybody could do."""

import pytest
from controllers.optimum import FLOORS, best, race

every_floor = pytest.mark.parametrize("floor", FLOORS)
every_planner = pytest.mark.parametrize("name", ["cooperative", "inheritance", "prioritized"])


@every_floor
@every_planner
def test_a_lone_robot_takes_the_shortest_way(name: str, floor: str) -> None:
    exact = best(floor, robots=1)
    for start, cost in race(name, floor, 40, robots=1):
        assert cost == exact.cost(start)


@pytest.mark.parametrize("following", [True, False])
@every_floor
@every_planner
def test_nobody_improves_on_the_best(name: str, floor: str, *, following: bool) -> None:
    """If a team did, or if it arrived from where nobody can, either it or the arbiter would be breaking the rules."""
    exact, arrived = best(floor, following=following), 0
    for start, cost in race(name, floor, 60, following=following):
        optimum = exact.cost(start)
        assert cost is None or (optimum is not None and cost >= optimum)
        arrived += cost is not None
    assert arrived > 0


def test_the_arbiter_gives_what_can_be_counted_by_hand() -> None:
    lay_by = best("lay-by")  # a row of five cells, with a shelf below the second and a station below the fourth
    assert lay_by.cost([((0, 4), 0), ((0, 0), 0)]) == 0  # both are there
    assert lay_by.cost([((0, 3), 1), ((0, 0), 0)]) == 1  # one has a cell to go
    assert lay_by.cost([((0, 3), 0), ((0, 0), 0)]) == 2  # and a turn
    # Face to face. One goes straight on. The other one steps aside: a turn, a cell, two turns, a cell and a turn.
    assert lay_by.cost([((0, 0), 1), ((0, 4), 3)]) == 4 + 4 + 6


def test_the_arbiter_knows_what_cannot_be_done() -> None:
    ring = best("three in a ring")
    assert ring.cost([((0, 0), 0), ((2, 1), 0), ((2, 2), 0)]) == 0
    assert ring.cost([((0, 0), 0), ((2, 2), 0), ((2, 1), 0)]) is None  # the last two would have to swap
