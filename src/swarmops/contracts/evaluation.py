"""What is kept of an episode, and what the statistics read."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from swarmops.contracts.config import Component, Seed, Strict
from swarmops.contracts.control import Weights
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Layout, Rules

Split = Literal["demo", "calibration", "train", "validation", "test"]


class Suite(Strict):
    """A closed list of scenarios. Two suites never share warehouse numbers, so they never share random numbers."""

    name: str
    split: Split
    maps: Annotated[tuple[str, ...], Field(min_length=1)]  # names in the catalogue
    fingerprints: tuple[str, ...]  # same order; a map that changed is an error
    rules: Rules
    episodes_per_map: PositiveInt
    first_env: NonNegativeInt
    seed: Seed = 0
    demand_seed: Seed = 0

    @model_validator(mode="after")
    def _one_fingerprint_per_map(self) -> Self:
        if len(self.maps) != len(self.fingerprints):
            raise ValueError(f"suite {self.name!r}: {len(self.maps)} maps and {len(self.fingerprints)} fingerprints")
        return self


class Scenario(Strict):
    """One episode that every method plays: floor plan, starting cells and sequence of orders."""

    suite: str
    split: Split
    map: str
    map_fingerprint: str
    seed: Seed
    demand_seed: Seed
    env: int
    episode: int


class Players(Strict):
    """Who took part. `Registry.describe` writes each one down with all its options, defaults included."""

    simulator: Component
    dispatcher: Component
    controller: Component


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    """All that happened in one episode of T steps. A metric is a function of this object and of nothing else: it does
    not know who was playing."""

    scenario: Scenario
    rules: Rules
    floor: WarehouseMap
    layout: Layout
    cells: NDArray[np.uint16]  # [T + 1, A]
    headings: NDArray[np.uint8]  # [T + 1, A]
    loads: NDArray[np.uint16]  # [T + 1, A]
    energy: NDArray[np.int32]  # [T + 1, A]
    shelf_cells: NDArray[np.uint16]  # [S] at the start
    actions: NDArray[np.uint8]  # [T, A]
    events: NDArray[np.uint32]  # [T, A]
    tasks: NDArray[np.uint8]  # [T + 1, A] the last row, like those above, comes after the last action
    goals: NDArray[np.uint16]  # [T + 1, A] goal cell, or NONE
    remaining: NDArray[np.uint16]  # [T + 1, A]
    # [O, 4] shelf, step created, step delivered or -1, robot or -1. First the delivered ones, and then the oldest.
    orders: NDArray[np.int64]
    rejected: int  # orders that found the list full, only in open loop
    decision_ms: NDArray[np.float32]  # [T] wall time of `Controller.act` over the warehouses that played at once
    digests: tuple[tuple[int, int], ...]  # (step, Simulator.digest) every 50 steps and at the end
    notes: Mapping[str, int] = field(default_factory=dict[str, int])


type Metric = Callable[[EpisodeTrace], Mapping[str, float]]


class EpisodeRow(Strict):
    """One line of `episodes.jsonl`. The statistics read these lines, never the simulator."""

    scenario: Scenario
    players: Players
    weights: Weights | None = None  # when the controller is a policy; the training seed is the unit of the statistics
    rules_fingerprint: str
    # Finite numbers: a metric leaves out what an episode does not define, such as the mean wait of no orders.
    metrics: dict[str, Annotated[float, Field(allow_inf_nan=False)]]
