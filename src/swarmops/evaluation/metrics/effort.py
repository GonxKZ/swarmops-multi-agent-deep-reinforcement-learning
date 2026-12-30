"""What the work costs."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import NONE, Action, Event
from swarmops.evaluation.metrics import METRICS


@METRICS.add("effort", Strict)
def effort(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """Cells and energy units of all the robots, and for each order delivered, also those of the trips back."""
    delivered = np.count_nonzero(trace.orders[:, 2] >= 0)
    values: dict[str, float] = {"cells_moved": int(np.count_nonzero(trace.events & Event.MOVED))}
    if trace.rules.energy.capacity:
        values["energy_spent"] = spent(trace).sum().item()
    if delivered:
        values |= {f"{name.split('_')[0]}_per_delivery": total / delivered for name, total in values.items()}
    return values


def spent(trace: EpisodeTrace) -> NDArray[np.int64]:
    """[T, A] energy units. The trace only says what was left, and a robot on a charger spends and gains at once."""
    energy, loaded = trace.rules.energy, trace.loads[:-1] != NONE
    # Whoever does not obey has waited, and so has whoever could not advance. A lift without effect has gone up.
    refused = (trace.events & (Event.BUSY | Event.DEPLETED | Event.INVALID)) != 0
    stopped = (trace.actions == Action.FORWARD) & (trace.events & Event.MOVED == 0)
    done = np.where(refused | stopped, Action.WAIT, trace.actions)
    costs = np.array([energy.wait, energy.move, energy.turn, energy.turn, energy.toggle])  # by action
    cost = np.where((done == Action.FORWARD) & loaded, energy.move_loaded, costs[done])
    return np.minimum(cost, trace.energy[:-1])
