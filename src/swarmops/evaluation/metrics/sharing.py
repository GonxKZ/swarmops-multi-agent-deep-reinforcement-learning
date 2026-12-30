"""Who does the work."""

from collections.abc import Mapping

import numpy as np
from scipy.special import chdtri

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import Event
from swarmops.evaluation.metrics import METRICS
from swarmops.evaluation.metrics.effort import spent
from swarmops.evaluation.stalls import broken


@METRICS.add("sharing", Strict)
def sharing(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """Jain's index of what each robot does in the time that it is neither charging nor broken: 1 if they all do the
    same. Few orders are never shared out evenly, so the index that chance would give goes with it."""
    robots = trace.rules.robots
    present = np.count_nonzero(~broken(trace) & (trace.events & Event.CHARGING == 0), axis=0)
    delivered = np.bincount(trace.orders[trace.orders[:, 2] >= 0, 3], minlength=robots)
    moved = np.count_nonzero(trace.events & Event.MOVED, axis=0)
    values: dict[str, float] = {}
    for name, work in (("jain", delivered), ("jain_distance", moved), ("jain_energy", spent(trace).sum(axis=0))):
        pace = work[present > 0] / present[present > 0]
        if pace.any():
            values[name] = (pace.sum() ** 2 / (len(pace) * (pace @ pace))).item()
    if total := delivered.sum().item():
        others = np.count_nonzero(present) - 1
        values["jain_chance"] = total / (total + others)
        # The index is D / (D + X), where X is Pearson's statistic: nearly chi-squared, with a mean of N - 1.
        values["jain_chance_p5"] = total / (total + float(chdtri(others, 0.05))) if others else 1.0
    if robots > 1:
        numbers = np.arange(robots) - (robots - 1) / 2
        values["robot_slope"] = (numbers @ delivered / (numbers @ numbers)).item()
    return values | {f"delivered_by_{robot}": count for robot, count in enumerate(delivered.tolist())}
