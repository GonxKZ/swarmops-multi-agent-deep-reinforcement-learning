"""Robots that do not get anywhere. It looks at where they are and where they go, never at who moves them."""

from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import PositiveInt

from swarmops.contracts.config import Strict
from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.grid import NONE, Event, Task
from swarmops.evaluation.ground import Ground, ground

_FREE: Final = -1  # nobody stands there
_FARTHER: Final = -2  # that neighbour is no way to the goal


class Thresholds(Strict):
    """Steps in a row from which it counts."""

    deadlock: PositiveInt = 10  # and an obstruction
    jam: PositiveInt = 20
    livelock: PositiveInt = 40


class Stalls(NamedTuple):
    """[T, A] each: the steps of every robot that belong to a run of that length.

    Whoever waits in a deadlock or an obstruction for long enough is in a jam too.
    """

    # It cannot get nearer to its goal even if everybody cooperates: it waits for a circle of robots that wait for each
    # other and cannot turn, or it is one of them.
    deadlock: NDArray[np.bool_]
    obstruction: NDArray[np.bool_]  # nor this one, but whom it waits for has nothing to do and stands in the way
    jam: NDArray[np.bool_]  # it has a task and does not leave its cell, for whatever reason
    livelock: NDArray[np.bool_]  # it moves, but it does not get nearer to its goal than it has already been


_DEFAULT: Final = Thresholds()


def find(trace: EpisodeTrace, thresholds: Thresholds = _DEFAULT) -> Stalls:
    """The steps that each robot loses in each of these ways."""
    plan, loaded = ground(trace.floor), trace.loads != NONE
    places, goals = plan.places(trace.cells, trace.layout), plan.places(trace.goals, trace.layout)
    left, ways = plan.routes(places, goals, loaded)
    parked, still = trace.tasks[:-1] == Task.IDLE, places[1:] == places[:-1]

    ahead = _ahead(plan, places[:-1], ways[:-1])
    waits = ~parked & (ahead >= 0).any(axis=2) & (ahead != _FREE).all(axis=2)
    # Most queues move on before anybody has to find out what they are waiting for, and in the others little changes.
    lasts = np.flatnonzero(_lasting(waits & still, thresholds.deadlock).any(axis=1))
    scenes = np.column_stack([ahead.reshape(len(ahead), -1), waits, parked])[lasts]
    changes = np.ones(len(scenes), np.bool_)
    changes[1:] = (scenes[1:] != scenes[:-1]).any(axis=1)
    seen, scene = lasts[changes], np.cumsum(changes) - 1
    circled, blocked = _sort(ahead[seen], waits[seen], parked[seen], following=trace.rules.following)
    deadlock, obstruction = np.zeros_like(waits), np.zeros_like(waits)
    deadlock[lasts], obstruction[lasts] = circled[scene], blocked[scene]

    # Whoever is charging, lifting a shelf or being served is where it has to be.
    expected = ~parked & (((trace.events & (Event.CHARGING | Event.BUSY)) == 0) | broken(trace))
    jam = _lasting(still & expected, thresholds.jam)

    # Each new goal starts from a lower floor, so that its distances are always below those of the ones before.
    legs = np.zeros(places.shape, np.int64)
    np.cumsum((goals[1:] != goals[:-1]) | (loaded[1:] != loaded[:-1]), axis=0, out=legs[1:])
    distance = left - legs * (NONE + 1)
    nearer = distance[1:] < np.minimum.accumulate(distance, axis=0)[:-1]
    going = expected & (left[:-1] > 0) & (left[:-1] < NONE)
    return Stalls(
        deadlock=_lasting(deadlock & still, thresholds.deadlock),
        obstruction=_lasting(obstruction & still, thresholds.deadlock),
        jam=jam,
        livelock=_lasting(going & ~nearer & ~jam, thresholds.livelock),
    )


def broken(trace: EpisodeTrace) -> NDArray[np.bool_]:
    """[T, A]: the steps that each robot loses to its breakdowns. One that lifts or is being served is busy too."""
    begun = np.cumsum((trace.events & Event.FAULT) != 0, axis=0)
    over = np.zeros_like(begun)
    over[trace.rules.fault_steps :] = begun[: -trace.rules.fault_steps]
    return begun > over


def _ahead(plan: Ground, places: NDArray[np.intp], ways: NDArray[np.uint8]) -> NDArray[np.int16]:
    """[T, A, 4] the robot in each neighbour, when that cell is nearer to the goal and there is one."""
    steps = np.arange(len(places))[:, None]
    standing = np.full((len(places), plan.size), _FREE, np.int16)
    standing[steps, places] = np.arange(places.shape[1])
    nearer = (ways[..., None] >> np.arange(4) & 1) != 0
    return np.where(nearer, standing[steps[..., None], places[..., None] + plan.around], _FARTHER)


def _sort(
    ahead: NDArray[np.int16], waits: NDArray[np.bool_], parked: NDArray[np.bool_], *, following: bool
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Of those that wait, the robots that nobody will let through: those that depend on a circle, and the rest."""
    steps, robots, ways = np.nonzero((ahead >= 0) & waits[..., None])
    graph = np.zeros((*waits.shape, waits.shape[1]), np.bool_)  # [steps, who, for whom]
    graph[steps, robots, ahead[steps, robots, ways]] = True
    reach = graph.copy()  # and through others
    for k in range(waits.shape[1]):
        reach |= reach[:, :, k, None] & reach[:, None, k]
    circle = np.diagonal(reach, axis1=1, axis2=2)
    leaves = ~waits & ~parked  # it will go away sooner or later
    if following:
        # Three robots or more, each behind the next one, can all advance at once. Two cannot: they would swap cells. In
        # a group where everybody depends on everybody there are only pairs if they form a tree.
        group, back = reach & reach.transpose(0, 2, 1), graph.transpose(0, 2, 1)
        one_way = (graph & group & ~back).any(axis=2)
        pairs = (group * (graph & back).sum(axis=2)[:, None]).sum(axis=2) // 2
        leaves |= (group & one_way[:, None]).any(axis=2) | (circle & (pairs >= group.sum(axis=2)))
    waits = waits & ~leaves & ~(reach & leaves[:, None]).any(axis=2)
    circle = circle & waits
    deadlock = waits & (circle | (reach & circle[:, None]).any(axis=2))
    return deadlock, waits & ~deadlock


def _lasting(steps: NDArray[np.bool_], least: int) -> NDArray[np.bool_]:
    """[T, A] the same runs of each robot, without those of fewer than `least` steps."""
    edges = np.diff(steps, axis=0, prepend=False, append=False)
    robots, when = np.nonzero(edges.T)  # of each robot, where a run starts and where it ends, in turns
    short = np.repeat(when[1::2] - when[::2] < least, 2)
    edges[when[short], robots[short]] = False
    return np.logical_xor.accumulate(edges, axis=0)[:-1]
