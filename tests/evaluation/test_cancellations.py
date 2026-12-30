"""Advances that came to nothing."""

import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.grid import Event


def test_each_one_has_its_cause() -> None:
    events = [
        [Event.MOVED, Event.MOVED],
        [Event.HIT_WALL, Event.LOST_RACE],
        [Event.SWAP, Event.SWAP],
        [Event.QUEUED, Event.DRAGGED],
        [Event.TURNED, Event.HIT_SHELF],
    ]
    assert measure("cancellations", scene(["XX..G"], [[(0, 1), (0, 2)]] * 6, events=events)) == {
        "advances": 9,
        "cancelled": 7,
        "cancelled_rate": pytest.approx(7 / 9),
        "cancelled_wall": 1,
        "cancelled_shelf": 1,
        "cancelled_race": 1,
        "cancelled_swap": 2,
        "cancelled_queue": 1,
        "cancelled_drag": 1,
    }


def test_nobody_has_tried_to_advance() -> None:
    values = measure("cancellations", scene(["XX..G"], [[(0, 1)]] * 6, events=Event.TURNED))
    assert "cancelled_rate" not in values
    assert set(values.values()) == {0}
