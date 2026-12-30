"""Orders for a shelf that has not gone back to its place."""

from collections.abc import Mapping

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import Event
from swarmops.evaluation.metrics import METRICS


@METRICS.add("unreturned", Strict)
def unreturned(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """The share of the deliveries whose shelf nobody had put down since the one before. They come nearly for free."""
    delivered = trace.orders[trace.orders[:, 2] >= 0]
    if not len(delivered):
        return {}
    steps, robots = np.nonzero(trace.events & Event.STOWED)
    shelves = np.concatenate([trace.loads[steps, robots], delivered[:, 0]])
    when = np.concatenate([steps + 1, delivered[:, 2]])
    story = np.lexsort((when, shelves))  # of each shelf, what happened to it in order
    shelves, deliveries = shelves[story], story >= len(steps)
    again = deliveries[1:] & deliveries[:-1] & (shelves[1:] == shelves[:-1])
    return {"unreturned": np.count_nonzero(again) / len(delivered)}
