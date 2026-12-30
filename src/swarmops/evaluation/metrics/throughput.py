"""How much work gets done."""

from collections.abc import Mapping

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.metrics import METRICS


@METRICS.add("throughput", Strict)
def throughput(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """Orders served in the episode, per step, and per hour with the duration of a step that the map assumes."""
    steps, delivered = len(trace.actions), int((trace.orders[:, 2] >= 0).sum())
    hours = steps * trace.floor.seconds_per_step / 3600
    return {"deliveries": delivered, "throughput": delivered / steps, "orders_per_hour": delivered / hours}
