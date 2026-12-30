"""Robots that do not get anywhere, drawn one case at a time."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pytest
from evaluation.scenes import Place, measure, scene
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import ArrayLike, NDArray
from strategies import floors, words

from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.grid import NONE, Cell, Event, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.evaluation.stalls import find
from swarmops.simulators.warehouse import distances

CORRIDOR = ["X......G"]  # one cell wide: nobody can overtake
ROOM = ["X..#", "#..#", "###G"]  # four cells in a square, and a way in from the left
SHELVES = [".XX.", "...G"]


def who(steps: NDArray[np.bool_]) -> set[int]:
    return set(np.flatnonzero(steps.any(axis=0)).tolist())


class Case(NamedTuple):
    rows: Sequence[str]
    places: Sequence[Place]
    goals: Sequence[Place | None]
    deadlocked: frozenset[int] = frozenset()
    obstructed: frozenset[int] = frozenset()
    following: bool = True
    loads: Sequence[int] = (NONE,)


CIRCLE = [(0, 1), (0, 2), (1, 2), (1, 1)]
NEXT = [(0, 2), (1, 2), (1, 1), (0, 1)]
CASES = {
    "face to face": Case(CORRIDOR, [(0, 3), (0, 4)], [(0, 7), (0, 0)], deadlocked=frozenset({0, 1})),
    "with others behind them": Case(
        CORRIDOR,
        [(0, 3), (0, 4), (0, 5), (0, 2)],
        [(0, 7), (0, 0), (0, 0), (0, 7)],
        deadlocked=frozenset({0, 1, 2, 3}),
    ),
    "a long queue that advances": Case(CORRIDOR, [(0, c) for c in range(6)], [(0, 7)] * 6),
    "a circle that can turn": Case(ROOM, CIRCLE, NEXT),
    "a circle that cannot": Case(ROOM, CIRCLE, NEXT, deadlocked=frozenset({0, 1, 2, 3}), following=False),
    "behind a circle that can turn": Case(ROOM, [*CIRCLE, (0, 0)], [*NEXT, (0, 1)]),
    "behind a circle that cannot": Case(
        ROOM, [*CIRCLE, (0, 0)], [*NEXT, (0, 1)], deadlocked=frozenset({0, 1, 2, 3, 4}), following=False
    ),
    "a parked robot in the only way": Case(
        CORRIDOR, [(0, 3), (0, 4), (0, 2)], [(0, 7), None, (0, 7)], obstructed=frozenset({0, 2})
    ),
    "a parked robot behind a deadlock": Case(
        CORRIDOR,
        [(0, 3), (0, 4), (0, 5), (0, 6)],
        [(0, 7), (0, 0), (0, 7), None],
        deadlocked=frozenset({0, 1}),
        obstructed=frozenset({2}),
    ),
    "one of them has another way": Case(["X......G", "........"], [(0, 3), (0, 4)], [(1, 7), (0, 0)]),
    "two separate deadlocks": Case(
        [*CORRIDOR, "########", *CORRIDOR],
        [(0, 3), (0, 4), (2, 5), (2, 6)],
        [(0, 7), (0, 0), (2, 7), (2, 0)],
        deadlocked=frozenset({0, 1, 2, 3}),
    ),
    "the one in front works where it is": Case(CORRIDOR, [(0, 6), (0, 7)], [(0, 7), (0, 7)]),
    "without a shelf it goes under the others": Case(SHELVES, [(0, 0), (1, 0)], [(0, 3), None]),
    "with a shelf it cannot": Case(
        SHELVES, [(0, 0), (1, 0)], [(0, 3), None], obstructed=frozenset({0}), loads=[0, NONE]
    ),
    "there is no way at all": Case(["X#.G"], [(0, 2)], [(0, 0)]),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_who_waits_for_whom(case: Case) -> None:
    """They stand still for ten steps, which is what it takes to be noticed."""
    trace = scene(
        case.rows,
        [case.places] * 11,
        goals=[case.goals],
        tasks=[Task.IDLE if goal is None else Task.FETCH for goal in case.goals],
        loads=case.loads,
        rules={"following": case.following},
    )
    found = find(trace)
    assert who(found.deadlock) == case.deadlocked
    assert who(found.obstruction) == case.obstructed
    assert not found.jam.any()  # it takes twenty steps
    assert not found.livelock.any()


def in_a_corridor(
    *columns: Sequence[int], goals: Sequence[Sequence[int]], tasks: ArrayLike = Task.FETCH, events: ArrayLike = 0
) -> EpisodeTrace:
    """Where each robot is at every moment, and where it goes."""
    robots = [[(0, column) for column in row] for row in zip(*columns, strict=True)]
    return scene(CORRIDOR, robots, goals=[[(0, goal) for goal in row] for row in goals], tasks=tasks, events=events)


def test_it_takes_ten_steps_and_then_all_of_them_count() -> None:
    came = [0, 1, 2, 3], [7, 6, 5, 4]
    nine = in_a_corridor(came[0] + [3] * 9, came[1] + [4] * 9, goals=[[7, 0]])
    assert measure("stalls", nine)["deadlocks"] == measure("stalls", nine)["deadlock_share"] == 0
    ten = in_a_corridor(came[0] + [3] * 10, came[1] + [4] * 10, goals=[[7, 0]])
    values = measure("stalls", ten)  # thirteen steps of two robots, the last ten of them face to face
    assert values["deadlocks"] == pytest.approx(1000 * 2 / 26)
    assert values["deadlock_share"] == pytest.approx(20 / 26)


def test_whoever_steps_back_starts_again() -> None:
    back = [3] * 9 + [2] + [3] * 9
    assert not find(in_a_corridor(back, [4] * 19, goals=[[7, 0]])).deadlock[:, 0].any()


@pytest.mark.parametrize(
    ("steps", "task", "event", "stuck"),
    [
        (19, Task.FETCH, 0, False),
        (20, Task.FETCH, 0, True),  # its way is free, and it does not take it
        (20, Task.IDLE, 0, False),  # nobody expects anything from it
        (20, Task.CHARGE, Event.CHARGING, False),
        (20, Task.DELIVER, Event.BUSY, False),  # lifting, or being served
    ],
)
def test_whoever_does_not_leave_a_cell_is_stuck(steps: int, task: Task, event: int, *, stuck: bool) -> None:
    values = measure("stalls", in_a_corridor([3] * (steps + 1), goals=[[7]], tasks=task, events=event))
    assert values["jams"] == (1000 / 20 if stuck else 0)
    assert values["jam_share"] == stuck
    assert values["deadlocks"] == values["obstructions"] == values["livelocks"] == 0


def test_a_broken_robot_is_stuck_too() -> None:
    """While it is broken it says that it is busy, like one that lifts a shelf."""
    events = np.full((30, 1), Event.BUSY)
    events[0] |= Event.FAULT
    for steps, stuck in ((30, True), (15, False)):
        trace = scene(CORRIDOR, [[(0, 3)]] * 31, goals=[[(0, 7)]], tasks=Task.FETCH, events=events)
        rules = trace.rules.model_copy(update={"fault_steps": steps})
        assert find(replace(trace, rules=rules)).jam.any() == stuck


def test_a_march_without_progress() -> None:
    """Back and forth: it moves all the time, and never gets nearer than it has already been."""
    walk = [3, 2] * 20 + [3]
    assert measure("stalls", in_a_corridor(walk[:40], goals=[[7]]))["livelocks"] == 0
    values = measure("stalls", in_a_corridor(walk, goals=[[7]]))
    assert values["livelocks"] == pytest.approx(1000 / 40)
    assert values["livelock_share"] == 1
    assert values["jams"] == values["deadlocks"] == 0


def test_a_step_nearer_is_progress() -> None:
    walk = [3, 2] * 10 + [3, 4] + [3, 2] * 10 + [3]
    assert not find(in_a_corridor(walk, goals=[[7]])).livelock.any()


def test_a_new_goal_starts_again() -> None:
    walk = [3, 2] * 30 + [3]
    assert find(in_a_corridor(walk, goals=[[7]])).livelock.sum() == 60
    assert not find(in_a_corridor(walk, goals=[[7]] * 30 + [[6]] * 31)).livelock.any()


def test_a_march_that_stops_is_a_jam() -> None:
    walk = [3, 2] * 15 + [3] * 25
    found = find(in_a_corridor(walk, goals=[[7]]))
    assert not found.livelock.any()
    assert found.jam.sum() == 24


def test_a_robot_that_works_at_its_goal_is_not_marching() -> None:
    charging = np.full((60, 1), Event.CHARGING)
    trace = in_a_corridor([7] * 61, goals=[[7]], tasks=Task.CHARGE, events=charging)
    assert not any(steps.any() for steps in find(trace))


def test_a_robot_that_is_being_served_is_not_marching() -> None:
    """It has been told where to go next, but the station has not finished with its shelf."""
    served = np.full((60, 1), Event.BUSY)
    trace = in_a_corridor([7] * 61, goals=[[0]], tasks=Task.STOW, events=served)
    assert not any(steps.any() for steps in find(trace))


# --- against the definition, word by word -----------------------------------------------------------------------------


def reach(waits: Mapping[int, set[int]], start: int, *, without: tuple[int, int] | None = None) -> set[int]:
    """The robots that `start` waits for, directly or not. One of the waits can be left out."""
    found, queue = set[int](), [start]
    for robot in queue:
        for other in waits.get(robot, set()):
            if (robot, other) != without and other not in found:
                found.add(other)
                queue.append(other)
    return found


def by_the_book(trace: EpisodeTrace) -> tuple[set[int], set[int]]:
    """Who is deadlocked and who is obstructed before the first step, as docs/medidas.md says it."""
    floor, layout = trace.floor, trace.layout
    storage: set[Place] = {(r, c) for r, c in np.argwhere(floor.flags == Cell.STORAGE).tolist()}
    places = [layout.position(cell) for cell in trace.cells[0].tolist()]
    standing = {place: robot for robot, place in enumerate(places)}
    parked = {robot for robot, task in enumerate(trace.tasks[0].tolist()) if task == Task.IDLE}
    ahead: dict[int, set[Place]] = {}
    for robot, (row, column) in enumerate(places):
        if trace.goals[0, robot] == NONE or robot in parked:
            continue
        goal = layout.position(int(trace.goals[0, robot]))
        resting = storage if trace.loads[0, robot] != NONE else set[Place]()
        steps = distances(floor, goal, resting, turns=False)[..., 0]
        ahead[robot] = {
            (r, c)
            for r, c in ((row - 1, column), (row, column + 1), (row + 1, column), (row, column - 1))
            if 0 <= r < steps.shape[0]
            and 0 <= c < steps.shape[1]
            and ((r, c) == goal or (r, c) not in resting)
            and steps[row, column] != NONE
            and int(steps[r, c]) + 1 == steps[row, column]
        }
    waiting = {robot for robot, cells in ahead.items() if cells and all(cell in standing for cell in cells)}
    while True:
        waits = {robot: {standing[cell] for cell in ahead[robot]} for robot in waiting}
        leaving = {robot for robot, others in waits.items() if others - waiting - parked}
        if not leaving and trace.rules.following:
            for robot, others in waits.items():
                for other in others & waiting:
                    if robot in reach(waits, other, without=(other, robot)):  # three or more, one behind another
                        leaving = {robot, other}
        if not leaving:
            break
        waiting -= leaving
    circles = {robot for robot in waiting if robot in reach(waits, robot)}
    deadlocked = {robot for robot in waiting if robot in circles or reach(waits, robot) & circles}
    return deadlocked, waiting - deadlocked


@settings(deadline=None, max_examples=300)
@given(floor=floors(largest=5, marks="....#XG"), noise=words, following=st.booleans())
def test_any_crowd_is_sorted_as_the_definition_says(floor: WarehouseMap, noise: int, *, following: bool) -> None:
    random = np.random.default_rng(noise)
    free: list[list[int]] = np.argwhere(floor.flags != Cell.WALL).tolist()
    count = int(random.integers(1, min(len(free), 12) + 1))
    here: list[int] = random.permutation(len(free))[:count].tolist()
    there: list[int] = random.integers(0, len(free), count).tolist()
    places, goals = ([(free[k][0], free[k][1]) for k in chosen] for chosen in (here, there))
    trace = scene(
        floor.rows,
        [places] * 11,
        goals=[goals],
        tasks=random.choice([Task.IDLE, Task.FETCH, Task.FETCH, Task.FETCH], count),
        loads=random.choice([NONE, NONE, 0], count),
        rules={"following": following},
    )
    found = find(trace)
    assert (who(found.deadlock), who(found.obstruction)) == by_the_book(trace)
