"""PPO with a critic that sees the whole warehouse. The rest is the same as in `ippo`."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from swarmops.learning.learners import LEARNERS
from swarmops.learning.options import PolicyGradient

if TYPE_CHECKING:
    from swarmops.learning.types import LearnerFactory


@LEARNERS.add("mappo", PolicyGradient)
def build(options: PolicyGradient) -> LearnerFactory:
    from swarmops.learning.ppo import PPO  # noqa: PLC0415 - only those who train need PyTorch

    return partial(PPO, options, central=True)
