"""How the traffic flows, as in a road: density, flow and speed of each zone, and how much longer the trips take."""

from collections.abc import Mapping
from typing import Final

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace, Metric
from swarmops.contracts.grid import Event, Task
from swarmops.evaluation.ground import ground
from swarmops.evaluation.metrics import METRICS

_PREFIXES: Final = {"all": "", "aisles": "aisle_", "stations": "station_"}


@METRICS.add("congestion", Strict)
def congestion(options: Strict) -> Metric:
    del options
    return measure


def measure(trace: EpisodeTrace) -> Mapping[str, float]:
    """Robots per cell, advances per cell and step, and cells per step. An advance counts in the cell that it leaves."""
    plan = ground(trace.floor)
    places, moved = plan.places(trace.cells[:-1], trace.layout), (trace.events & Event.MOVED) != 0
    values: dict[str, float] = {}
    for zone, prefix in _PREFIXES.items():
        cells = plan.zones[zone]
        size, inside = np.count_nonzero(cells) * len(places), cells[places]
        if size:
            time, advances = np.count_nonzero(inside), np.count_nonzero(inside & moved)
            values |= {f"{prefix}density": time / size, f"{prefix}flow": advances / size}
            if time:
                values[f"{prefix}speed"] = advances / time
    return values | _delay(trace)


def _delay(trace: EpisodeTrace) -> dict[str, float]:
    """How many times longer the finished trips have taken than if nobody had been in the way.

    One goes from the moment in which a robot gets its last order until it delivers it, and another one, from there
    until it leaves the shelf. The steps in which a robot does not obey, because it is lifting, being served or broken,
    are not traffic.
    """
    tasks, clock = trace.tasks, np.arange(len(trace.tasks))[:, None]
    # Without a shelf, a new goal is a new trip. With one, a nearer place to leave it is not, but another order is.
    trip = np.where(tasks == Task.FETCH, trace.goals, trace.loads).astype(np.int64) * len(Task) + tasks
    begins = np.ones(trip.shape, np.bool_)
    begins[1:] = (trip[1:] != trip[:-1]) | ((trace.events & Event.DELIVERED) != 0)
    since = np.maximum.accumulate(np.where(begins, clock, 0), axis=0)
    obeyed = np.zeros(trip.shape, np.int64)
    np.cumsum((trace.events & Event.BUSY) == 0, axis=0, out=obeyed[1:])

    ends, robots = np.nonzero(trace.events & (Event.DELIVERED | Event.STOWED))
    starts, stowed = since[ends, robots], (trace.events[ends, robots] & Event.STOWED) != 0
    fetched = ~stowed & (starts > 0) & (tasks[starts - 1, robots] == Task.FETCH)
    starts = np.where(fetched, since[starts - 1, robots], starts)
    taken = obeyed[ends + 1, robots] - obeyed[starts, robots]
    lifting = (fetched | stowed) * (trace.rules.lift_steps - 1)  # `remaining` counts them, but nobody obeys meanwhile
    needed = (trace.remaining[starts, robots] - lifting).sum()
    return {"trip_delay": (taken.sum() / needed).item()} if needed > 0 else {}
