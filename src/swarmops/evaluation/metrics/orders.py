"""How long the orders wait."""

from collections.abc import Mapping

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.metrics import METRICS


@METRICS.add("orders", Strict)
def orders(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """In steps. The mean, the median and the 95th percentile are of the orders delivered, so they come out better than
    they are: the longest wait counts what the others have been waiting too, and there is how many are left."""
    steps, (_, created, delivered, _) = len(trace.events), trace.orders.T
    done = delivered >= 0
    waits = np.where(done, delivered, steps) - created
    values: dict[str, float] = {}
    if done.any():
        median, slow = np.percentile(waits[done], [50, 95]).tolist()
        values |= {"order_wait_mean": waits[done].mean().item(), "order_wait_median": median, "order_wait_p95": slow}
    if len(waits):
        values["order_wait_max"] = waits.max().item()
    values["orders_open_mean"] = waits.sum().item() / steps
    values["orders_left_open"] = int(np.count_nonzero(~done))
    if trace.rules.arrivals_per_step is not None:
        values["orders_rejected"] = trace.rejected
    return values
