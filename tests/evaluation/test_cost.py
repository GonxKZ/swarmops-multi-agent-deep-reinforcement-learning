"""Measuring has to be cheap: the study has 146,000 episodes."""

import time

import numpy as np
from recording import record
from strategies import Game

from swarmops.contracts.config import Component
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules
from swarmops.evaluation.metrics import METRICS

# As crowded as in the study: 12 robots, 80 aisle cells and 48 shelves.
_ROWS = ["." * 11, *[".XX.XX.XX.."] * 4, "." * 11, *[".XX.XX.XX.."] * 4, "." * 11, "...G...G..."]


def test_all_the_metrics_of_an_episode_take_less_than_20_ms() -> None:
    rules = Rules(robots=12, open_orders=12, episode_steps=500)
    (trace,) = record(Game(rules, Batch(), [WarehouseMap.from_rows("crowd", _ROWS)], np.zeros((0, 1, 12), np.uint8)))
    metrics = [METRICS.build(Component(name=name)) for name in METRICS.names()]
    assert METRICS.build(Component(name="stalls"))(trace)["jams"] > 0  # the detector has something to look at

    def measure() -> float:
        start = time.thread_time()
        for metric in metrics:
            metric(trace)
        return time.thread_time() - start

    assert min(measure() for _ in range(20)) < 0.020
