"""What the time goes into."""

from collections.abc import Mapping

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import Action, Task
from swarmops.evaluation.metrics import METRICS


@METRICS.add("tasks", Strict)
def tasks(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """The share of the time of the robots that goes to each task, and the one in which they choose to wait with
    something to do. Whoever charges, or does not obey, does not choose."""
    current = trace.tasks[:-1]
    counts = np.bincount(current.ravel(), minlength=len(Task)).tolist()
    waiting = (current != Task.IDLE) & (trace.actions == Action.WAIT) & (trace.events == 0)
    shares = {f"time_{task.name.lower()}": count / current.size for task, count in zip(Task, counts, strict=True)}
    return shares | {"time_waiting": np.count_nonzero(waiting) / current.size}
