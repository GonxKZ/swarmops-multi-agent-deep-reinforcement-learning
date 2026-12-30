"""Windowed cooperative A*, corrected for robots that turn: the planner to beat."""

from typing import Annotated, Literal

from pydantic import Field

from swarmops.contracts.config import Strict
from swarmops.controllers import CONTROLLERS
from swarmops.controllers.planner import Planner


class Options(Strict):
    window: Annotated[int, Field(ge=1, le=255)] = 10
    reserve: Annotated[int, Field(ge=0, le=255)] = 3
    fallback: Literal["inheritance", "wait"] = "inheritance"
    nodes: Annotated[int, Field(ge=1)] = 100_000


@CONTROLLERS.add("cooperative", Options)
def cooperative(options: Options) -> Planner:
    return Planner(
        "cooperative",
        window=options.window,
        reserve=options.reserve,
        inherits=options.fallback == "inheritance",
        nodes=options.nodes,
    )
