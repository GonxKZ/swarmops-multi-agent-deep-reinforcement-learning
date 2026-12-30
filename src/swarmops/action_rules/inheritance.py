"""Priority inheritance behind a policy: the network says what each robot would like, and nobody crashes."""

import numpy as np
from numpy.typing import NDArray

from swarmops.action_rules import ACTION_RULES
from swarmops.action_rules.gumbel import drawn
from swarmops.contracts.config import Strict
from swarmops.contracts.simulation import Simulator
from swarmops.controllers.planner import Native, scene


@ACTION_RULES.add("inheritance", Strict)
class Inheritance(Native):
    """The planner `inheritance`, with the scores of a network where that one has distances.

    The scores are drawn as `sample` draws them, so a robot with nobody in its way does the same with both rules. The
    network still decides with what it sees, but this rule looks at all the robots: the whole is no longer
    decentralised, and its level says so.
    """

    def __init__(self, options: Strict) -> None:
        del options
        super().__init__("inheritance")

    def choose(self, simulator: Simulator, scores: NDArray[np.float32], actions: NDArray[np.uint8]) -> None:
        self.team_for(simulator).choose(*scene(simulator), drawn(simulator, scores), actions)
