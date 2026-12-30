"""The value of the team mixes those of its robots. The mixture depends on the warehouse, and never falls when one of
them rises."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from swarmops.learning.learners import LEARNERS
from swarmops.learning.options import ActionValue

if TYPE_CHECKING:
    from swarmops.learning.types import LearnerFactory


@LEARNERS.add("qmix", ActionValue)
def build(options: ActionValue) -> LearnerFactory:
    from swarmops.learning.q_learning import QLearning  # noqa: PLC0415 - only those who train need PyTorch

    return partial(QLearning, options, mixture="monotonic")
