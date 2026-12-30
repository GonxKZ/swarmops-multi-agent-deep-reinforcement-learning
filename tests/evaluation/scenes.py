"""Episodes written by hand: a test says what matters to it, and nothing else happens."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace, Scenario
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Layout, Rules
from swarmops.evaluation.metrics import METRICS

type Place = tuple[int, int]  # row and column


def scene(  # noqa: PLR0913 - each test writes two or three of them
    rows: Sequence[str],
    robots: Sequence[Sequence[Place]],
    *,
    goals: Sequence[Sequence[Place | None]] = ((None,),),
    orders: Sequence[Sequence[int]] = (),
    rejected: int = 0,
    decision_ms: ArrayLike = 0.0,
    notes: dict[str, int] | None = None,
    seconds_per_step: float = 5.0,
    rules: dict[str, Any] | None = None,
    **arrays: ArrayLike,
) -> EpisodeTrace:
    """`robots` says where all of them are before each step, and after the last one.

    `goals` and the other arrays are spread over the steps and the robots: one row for all the steps, or one for each.
    """
    steps, count = len(robots) - 1, len(robots[0])
    floor = WarehouseMap.from_rows("drawn", rows, seconds_per_step)
    chosen = Rules.model_validate({"robots": count, "open_orders": 1, "episode_steps": steps} | (rules or {}))
    layout = Layout(*floor.flags.shape, border=chosen.sensor_range)

    def cells(places: Sequence[Sequence[Place | None]]) -> NDArray[np.uint16]:
        ids = [[NONE if place is None else layout.cell(*place) for place in row] for row in places]
        return np.broadcast_to(np.array(ids, np.uint16), (steps + 1, count)).copy()

    def spread(name: str, dtype: DTypeLike, default: int = 0, *, after: int = 1) -> NDArray[Any]:
        return np.broadcast_to(np.asarray(arrays.pop(name, default), dtype), (steps + after, count)).copy()

    shelves: list[list[int]] = np.argwhere(floor.flags == Cell.STORAGE).tolist()
    trace = EpisodeTrace(
        scenario=Scenario(
            suite="drawn",
            split="demo",
            map=floor.name,
            map_fingerprint=floor.fingerprint,
            seed=0,
            demand_seed=0,
            env=0,
            episode=0,
        ),
        rules=chosen,
        floor=floor,
        layout=layout,
        cells=cells(robots),
        headings=spread("headings", np.uint8),
        loads=spread("loads", np.uint16, NONE),
        energy=spread("energy", np.int32),
        shelf_cells=np.array([layout.cell(r, c) for r, c in shelves], np.uint16),
        actions=spread("actions", np.uint8, after=0),
        events=spread("events", np.uint32, after=0),
        tasks=spread("tasks", np.uint8),
        goals=cells(goals),
        remaining=spread("remaining", np.uint16),
        orders=np.array(orders, np.int64).reshape(-1, 4),
        rejected=rejected,
        decision_ms=np.broadcast_to(np.asarray(decision_ms, np.float32), (steps,)).copy(),
        digests=(),
        notes=notes or {},
    )
    assert not arrays, f"a trace has no {sorted(arrays)}"
    return trace


def measure(name: str, trace: EpisodeTrace) -> dict[str, float]:
    """What a metric with its default options says of an episode."""
    return dict(METRICS.build(Component(name=name))(trace))
