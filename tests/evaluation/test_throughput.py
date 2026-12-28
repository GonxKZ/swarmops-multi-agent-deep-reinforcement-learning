from dataclasses import replace

import numpy as np
import pytest
from recording import record
from strategies import Game

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules
from swarmops.evaluation.metrics import METRICS


def an_episode(orders: list[list[int]], steps: int, seconds_per_step: float) -> EpisodeTrace:
    floor = WarehouseMap.from_rows("small", ["XX..G"])
    rules = Rules(robots=1, open_orders=1, episode_steps=steps)
    (trace,) = record(Game(rules, Batch(), [floor], np.zeros((0, 1, 1), np.uint8)))
    timed = WarehouseMap("small", floor.flags, seconds_per_step)
    return replace(trace, floor=timed, orders=np.array(orders, np.int64).reshape(-1, 4))


def test_only_delivered_orders_count() -> None:
    measure = METRICS.build(Component(name="throughput"))
    orders = [[0, 0, 9, 0], [1, 9, 20, 0], [0, 20, 40, 0], [1, 40, -1, -1]]
    assert measure(an_episode(orders, steps=40, seconds_per_step=5.0)) == pytest.approx(
        {"deliveries": 3, "throughput": 3 / 40, "orders_per_hour": 54}  # three in 200 seconds
    )
    assert measure(an_episode(orders, steps=40, seconds_per_step=2.0))["orders_per_hour"] == pytest.approx(135)
    assert measure(an_episode([], steps=40, seconds_per_step=5.0)) == {
        "deliveries": 0,
        "throughput": 0,
        "orders_per_hour": 0,
    }
