"""Advances that came to nothing."""

import numpy as np
import pytest
from evaluation.scenes import measure, scene

from swarmops.contracts.grid import Event


def test_each_one_has_its_cause() -> None:
    causes = [Event.HIT_WALL, Event.HIT_SHELF, Event.LOST_RACE, Event.SWAP, Event.QUEUED, Event.DRAGGED]
    events = np.repeat([*causes, Event.MOVED, Event.TURNED], [1, 2, 3, 4, 5, 6, 8, 1]).reshape(15, 2)
    assert measure("cancellations", scene(["XX..G"], [[(0, 1), (0, 2)]] * 16, events=events)) == {
        "advances": 29,
        "cancelled": 21,
        "cancelled_rate": pytest.approx(21 / 29),
        "cancelled_wall": 1,
        "cancelled_shelf": 2,
        "cancelled_race": 3,
        "cancelled_swap": 4,
        "cancelled_queue": 5,
        "cancelled_drag": 6,
    }


def test_nobody_has_tried_to_advance() -> None:
    values = measure("cancellations", scene(["XX..G"], [[(0, 1)]] * 6, events=Event.TURNED))
    assert "cancelled_rate" not in values
    assert set(values.values()) == {0}
