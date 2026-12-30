"""Orders for a shelf that has not gone back to its place."""

import numpy as np
import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.grid import NONE, Event


def test_a_shelf_that_is_delivered_twice_without_going_back() -> None:
    events, loads = np.zeros((20, 2), np.uint32), np.full((21, 2), NONE)
    loads[:, 0] = 0  # robot 0 never lets shelf 0 go, and robot 1 leaves shelf 1 in step 7
    loads[:8, 1], events[7, 1], loads[10:, 1] = 1, Event.STOWED, 1
    orders = [[1, 0, 4, 1], [0, 0, 5, 0], [0, 5, 9, 0], [1, 4, 12, 1], [0, 9, -1, -1]]
    trace = scene(["XX..G"], [[(0, 1), (0, 2)]] * 21, events=events, loads=loads, orders=orders)
    assert measure("unreturned", trace) == {"unreturned": pytest.approx(1 / 4)}


def test_leaving_it_and_coming_back_for_it_is_enough() -> None:
    events, loads = np.zeros((20, 2), np.uint32), np.full((21, 2), NONE)
    loads[:9, 0], events[8, 0], loads[12:, 1] = 0, Event.STOWED, 0  # and another robot can be the one that comes back
    trace = scene(["XX..G"], [[(0, 1), (0, 2)]] * 21, events=events, loads=loads, orders=[[0, 0, 5, 0], [0, 5, 19, 1]])
    assert measure("unreturned", trace) == {"unreturned": 0}


def test_without_deliveries_there_is_nothing_to_say() -> None:
    assert measure("unreturned", scene(["XX..G"], [[(0, 1)]] * 5)) == {}
