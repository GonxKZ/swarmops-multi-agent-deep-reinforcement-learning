"""The reward that a policy is trained with, added up."""

import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.grid import Task


def test_the_return_of_one_robot() -> None:
    """From the shelf to the station there are three cells, so a round trip takes six actions in this map."""
    way = [[(0, 0)], [(0, 1)], [(0, 2)], [(0, 3)]]
    trace = scene(["X..G"], way, tasks=Task.DELIVER, remaining=[[4], [3], [2], [0]], orders=[[0, 0, 3, 0]])
    nearer = ((4 - 0.99 * 3) + (3 - 0.99 * 2) + (2 - 0.99 * 0)) / 6
    assert measure("returns", trace) == pytest.approx({"mean_return": 1 + nearer, "potential_return": nearer})


def test_it_is_the_mean_of_the_robots() -> None:
    trace = scene(["X..G"], [[(0, 1), (0, 2)]] * 2, remaining=[[6, 0], [0, 0]], orders=[[0, 0, 1, 0]])
    assert measure("returns", trace) == pytest.approx({"mean_return": 1 / 2 + 1 / 2, "potential_return": 1 / 2})


def test_another_order_takes_the_robot_away_from_the_end() -> None:
    """What it had left goes up, and the potential takes back what it had given."""
    trace = scene(["X..G"], [[(0, 1)]] * 2, remaining=[[0], [12]], orders=[[0, 0, 1, 0]])
    assert measure("returns", trace)["mean_return"] == pytest.approx(1 - 0.99 * 2)


def test_nobody_can_get_from_the_shelves_to_the_station() -> None:
    """Without a round trip to measure with, only the deliveries are left."""
    assert measure("returns", scene(["X#G"], [[(0, 0)]] * 3)) == {"mean_return": 0}


def test_an_episode_in_which_nothing_happens() -> None:
    values = measure("returns", scene(["X..G"], [[(0, 1)]] * 3))
    assert values == {"mean_return": 0, "potential_return": 0}
