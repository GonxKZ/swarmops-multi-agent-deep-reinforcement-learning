"""Who does the work."""

from collections import Counter
from collections.abc import Iterator, Sequence
from math import factorial
from typing import Any

import numpy as np
import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.grid import Event


def shared(deliveries: Sequence[int], steps: int = 10, **more: Any) -> EpisodeTrace:
    """Each robot with as many deliveries as it says there."""
    orders = [[0, 0, steps, robot] for robot, count in enumerate(deliveries) for _ in range(count)]
    robots = [(0, column) for column in range(len(deliveries))]
    return scene(["X" * len(deliveries) + "G"], [robots] * (steps + 1), orders=orders, **more)


def test_a_few_robots_do_it_all() -> None:
    assert measure("sharing", shared([3, 1, 0, 0])) == pytest.approx(
        {
            "jain": 16 / (4 * 10),
            "jain_chance": 4 / (4 + 3),
            "jain_chance_p5": 4 / (4 + 7.814727903),  # what chi-squared with 3 degrees of freedom leaves 5 % above
            "robot_slope": -1,  # one delivery less for each number
            "delivered_by_0": 3,
            "delivered_by_1": 1,
            "delivered_by_2": 0,
            "delivered_by_3": 0,
        }
    )


def test_everybody_does_the_same() -> None:
    values = measure("sharing", shared([5, 5, 5]))
    assert values["jain"] == pytest.approx(1)
    assert values["robot_slope"] == 0


def test_distance_and_energy_are_shared_too() -> None:
    events = np.zeros((10, 2), np.uint32)
    events[:9, 0] = events[:3, 1] = Event.MOVED
    trace = shared([1, 1], events=events, actions=events, energy=1000, rules={"energy": {"capacity": 1000}})
    values = measure("sharing", trace)
    assert values["jain_distance"] == pytest.approx(144 / (2 * 90))
    assert values["jain_energy"] == pytest.approx(144 / (2 * 90))  # two units for each cell


def test_a_robot_that_was_not_there_half_of_the_time_owes_half() -> None:
    charging = np.zeros((10, 2), np.uint32)
    charging[:5, 1] = Event.CHARGING
    assert measure("sharing", shared([4, 2], events=charging))["jain"] == pytest.approx(1)
    broken = np.zeros((10, 2), np.uint32)
    broken[2, 1] = broken[7, 1] = Event.FAULT  # three steps, and another three
    assert measure("sharing", shared([10, 4], events=broken, rules={"fault_steps": 3}))["jain"] == pytest.approx(1)


def test_a_robot_that_was_never_there_owes_nothing() -> None:
    """It is broken from the first step to the last one, and even so it spends energy."""
    broken = np.zeros((10, 2), np.uint32)
    broken[0, 1] = Event.FAULT
    rules = {"fault_steps": 10, "energy": {"capacity": 1000, "wait": 1}}
    values = measure("sharing", shared([3, 0], events=broken, energy=1000, rules=rules))
    assert values["jain"] == values["jain_energy"] == values["jain_chance"] == 1
    values = measure("sharing", shared([0], events=broken[:, 1:], energy=1000, rules=rules))
    assert values == {"delivered_by_0": 0}


def test_a_single_robot_shares_with_nobody() -> None:
    assert measure("sharing", shared([7])) == {"jain": 1, "jain_chance": 1, "jain_chance_p5": 1, "delivered_by_0": 7}


def test_without_deliveries_there_is_nothing_to_share() -> None:
    assert measure("sharing", shared([0, 0])) == {"robot_slope": 0, "delivered_by_0": 0, "delivered_by_1": 0}


def splits(total: int, robots: int) -> Iterator[tuple[int, ...]]:
    if robots == 1:
        yield (total,)
        return
    for first in range(total + 1):
        yield from ((first, *rest) for rest in splits(total - first, robots - 1))


@pytest.mark.parametrize(("total", "robots"), [(20, 4), (12, 3), (40, 3), (18, 5)])
def test_what_chance_would_give(total: int, robots: int) -> None:
    """Against every way to share the orders out, each with its probability."""
    odds = Counter[float]()
    for split in splits(total, robots):
        index = total**2 / (robots * sum(count**2 for count in split))
        odds[index] += factorial(total) / np.prod([float(factorial(count)) for count in split]) / robots**total
    assert sum(odds.values()) == pytest.approx(1)
    mean = sum(index * chance for index, chance in odds.items())
    below, fifth = 0.0, 0.0
    for fifth in sorted(odds):
        below += odds[fifth]
        if below >= 0.05:
            break
    values = measure("sharing", shared([total] + [0] * (robots - 1)))
    assert values["jain_chance"] == pytest.approx(mean, abs=0.02)
    assert values["jain_chance_p5"] == pytest.approx(fifth, abs=0.02)
