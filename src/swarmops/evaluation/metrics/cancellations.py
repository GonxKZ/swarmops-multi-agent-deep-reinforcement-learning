"""Advances that came to nothing."""

from collections.abc import Mapping
from typing import Final

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import Event
from swarmops.evaluation.metrics import METRICS

_CAUSES: Final = {
    "wall": Event.HIT_WALL,
    "shelf": Event.HIT_SHELF,
    "race": Event.LOST_RACE,
    "swap": Event.SWAP,
    "queue": Event.QUEUED,
    "drag": Event.DRAGGED,
}


@METRICS.add("cancellations", Strict)
def cancellations(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """How many times a robot asked to advance, how many it could not, and why. There is one cause for each time."""
    causes = {f"cancelled_{name}": int(np.count_nonzero(trace.events & event)) for name, event in _CAUSES.items()}
    cancelled = sum(causes.values())
    advances = cancelled + int(np.count_nonzero(trace.events & Event.MOVED))
    rate = {"cancelled_rate": cancelled / advances} if advances else {}
    return {"advances": advances, "cancelled": cancelled} | rate | causes
