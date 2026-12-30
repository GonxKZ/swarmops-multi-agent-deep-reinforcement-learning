"""Priority inheritance with backtracking (PIBT), for robots that turn: the cheap planner."""

from swarmops.contracts.config import Strict
from swarmops.controllers import CONTROLLERS
from swarmops.controllers.planner import Planner


@CONTROLLERS.add("inheritance", Strict)
def inheritance(options: Strict) -> Planner:
    del options
    return Planner("inheritance", ())
