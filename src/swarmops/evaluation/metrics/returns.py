"""The reward that a policy is trained with, added up."""

from collections.abc import Mapping
from functools import partial
from typing import Annotated

import numpy as np
from pydantic import Field

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.evaluation.ground import ground
from swarmops.evaluation.metrics import METRICS


class Returns(Strict):
    discount: Annotated[float, Field(ge=0, le=1)] = 0.99  # that of the learners: the potential depends on it


@METRICS.add("returns", Returns)
def returns(options: Returns) -> Metric:
    return partial(measure, discount=options.discount)


def measure(trace: EpisodeTrace, discount: float) -> Mapping[str, float]:
    """The mean of the robots, without discount: the orders that each one delivers, and how much nearer it gets to the
    end of what it has in hand, in round trips of this map. The second part is given on its own too."""
    robots, trip = trace.rules.robots, ground(trace.floor).round_trip
    delivered = np.count_nonzero(trace.orders[:, 2] >= 0) / robots
    if trip is None:  # nobody has anything to do in a map like that
        return {"mean_return": delivered}
    left = trace.remaining.astype(np.float64)
    potential = (left[:-1] - discount * left[1:]).sum().item() / (robots * trip)
    return {"mean_return": delivered + potential, "potential_return": potential}
