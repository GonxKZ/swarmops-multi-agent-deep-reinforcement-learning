"""How long the controller takes to decide."""

from collections.abc import Mapping

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.metrics import METRICS


@METRICS.add("latency", Strict)
def latency(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """In milliseconds, for all the robots of the warehouse at once. It only means something when a single warehouse was
    playing with a single thread: a trace does not say so, and `swarmops evaluate` leaves it out otherwise."""
    median, slow, worst = np.percentile(trace.decision_ms.astype(np.float64), [50, 99, 100]).tolist()
    return {"decision_ms_median": median, "decision_ms_p99": slow, "decision_ms_max": worst}
