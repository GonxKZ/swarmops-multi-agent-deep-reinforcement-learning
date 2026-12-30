"""What the controller has counted."""

from collections.abc import Mapping

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.metrics import METRICS


@METRICS.add("notes", Strict)
def notes(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """With its own names: the plans that a planner did not find, or the nodes that it opened."""
    return dict(trace.notes)
