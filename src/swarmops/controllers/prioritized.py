"""Classical prioritized planning, the one in the textbooks."""

from typing import Annotated

from pydantic import Field

from swarmops.contracts.config import Strict
from swarmops.controllers import CONTROLLERS
from swarmops.controllers.planner import Planner


class Options(Strict):
    horizon: Annotated[int, Field(ge=1, le=4096)] = 256
    nodes: Annotated[int, Field(ge=1)] = 100_000


@CONTROLLERS.add("prioritized", Options)
def prioritized(options: Options) -> Planner:
    return Planner("prioritized", ("failed_plans", "opened_nodes"), horizon=options.horizon, nodes=options.nodes)
