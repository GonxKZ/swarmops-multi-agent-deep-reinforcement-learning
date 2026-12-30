"""Every robot estimates the value of its own actions, as if the others were part of the warehouse."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from swarmops.learning.learners import LEARNERS
from swarmops.learning.options import ActionValue

if TYPE_CHECKING:
    from swarmops.learning.types import LearnerFactory


@LEARNERS.add("idqn", ActionValue)
def build(options: ActionValue) -> LearnerFactory:
    from swarmops.learning.q_learning import QLearning  # noqa: PLC0415 - only those who train need PyTorch

    return partial(QLearning, options, mixture="none")
