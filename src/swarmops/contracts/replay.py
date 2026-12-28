"""The file `*.swarm.json.gz`: how to play an episode again, and what happened in it.

`viewer/schema/replay.schema.json` is generated from these classes, and the viewer checks its types against it.
"""

from typing import Literal

from swarmops.contracts.config import Seed, Strict
from swarmops.contracts.control import Weights
from swarmops.contracts.evaluation import Players
from swarmops.contracts.simulation import Rules

type Series = tuple[tuple[int, ...], ...]  # one list per robot: first value, then differences


class Recipe(Strict):
    """The input of the simulator that `Author.players` names. Playing it again has to give the same digests."""

    package: str
    commit: str
    rules_version: int
    rules: Rules
    seed: Seed
    demand_seed: Seed
    env: int
    episode: int
    actions: tuple[str, ...]  # one string per robot, one digit per step
    digests: tuple[tuple[int, str], ...]  # step and 16 hexadecimal digits


class Author(Strict):
    """Who moved the robots."""

    players: Players
    level: int
    weights: Weights | None = None


class Floor(Strict):
    """Shelf k starts in the k-th storage cell of `rows`, in reading order."""

    name: str
    sha256: str  # WarehouseMap.fingerprint
    rows: tuple[str, ...]  # top row first
    seconds_per_step: float


class Columns(Strict):
    """Cells are `row * width + column`, without border; -1 stands for none."""

    cell: Series
    heading: Series
    load: Series
    goal: Series
    events: Series
    energy: Series


class Replay(Strict):
    """`version` goes up when a field changes its meaning. The viewer rejects versions it does not know."""

    format: Literal["swarmops-replay"] = "swarmops-replay"
    version: Literal[1] = 1
    recipe: Recipe
    author: Author
    floor: Floor
    robots: int
    steps: int
    columns: Columns
    orders: tuple[tuple[int, int, int, int], ...]  # shelf, step created, step delivered or -1, robot or -1
