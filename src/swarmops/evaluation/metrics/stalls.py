"""Robots that do not get anywhere."""

from collections.abc import Mapping
from functools import partial

import numpy as np

from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.metrics import METRICS
from swarmops.evaluation.stalls import Stalls, Thresholds, find


@METRICS.add("stalls", Thresholds)
def stalls(options: Thresholds) -> Metric:
    return partial(measure, thresholds=options)


def measure(trace: EpisodeTrace, thresholds: Thresholds) -> Mapping[str, float]:
    """How many times each thing happens for every 1000 steps of a robot, and the share of the steps that it takes."""
    values, total = dict[str, float](), trace.events.size
    for name, steps in zip(Stalls._fields, find(trace, thresholds), strict=True):
        starts = np.count_nonzero(steps[0]) + np.count_nonzero(steps[1:] & ~steps[:-1])
        values |= {f"{name}s": 1000 * starts / total, f"{name}_share": np.count_nonzero(steps) / total}
    return values
