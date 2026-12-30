"""The best that a team of two or three robots can do, looking at all of them at once: the arbiter of the planners.

Each robot has a cell to go to and stays there. The cost of a team is the number of steps that its robots do not spend
waiting at their goals.
"""

import itertools
from functools import cache

import numpy as np
from controllers.match import build
from numpy.typing import NDArray

from swarmops.contracts.config import Component
from swarmops.contracts.control import Goals
from swarmops.contracts.grid import Action, Cell, Event, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, StepArrays
from swarmops.simulators import SIMULATORS

type Place = tuple[int, int]  # row and column
type Start = list[tuple[Place, int]]  # cell and heading of each robot

# Drawings and goals. The goals are chargers, where whoever arrives can stay, and no map goes without a shelf and a
# station.
FLOORS: dict[str, tuple[list[str], list[Place]]] = {
    "room": (["C.X", ".#.", "G.C"], [(0, 0), (2, 2)]),
    "crossroads": (["#C#", "C.X", "#G#"], [(0, 1), (1, 0)]),
    "lay-by": (["C...C", "#X#G#"], [(0, 4), (0, 0)]),
    "three in a ring": (["C.X", ".#.", "GCC"], [(0, 0), (2, 1), (2, 2)]),  # nobody can overtake
    "three in a yard": (["C.C", "GXC"], [(0, 0), (0, 2), (1, 2)]),
}
_FAR = 2**20
_STEPS = 60  # long enough for whoever is ever going to arrive


class Joint:
    """The cost from every joint position. It knows nothing about how the planners search: it starts from the end and
    lowers its estimates, one action of the whole team at a time, until none of them changes."""

    def __init__(self, floor: WarehouseMap, goals: list[Place], *, following: bool = True) -> None:
        self._cells: list[Place] = [(row, column) for row, column in np.argwhere(floor.flags != Cell.WALL).tolist()]
        number = {cell: k for k, cell in enumerate(self._cells)}
        # [places, actions]: where waiting, a turn to each side and advancing lead. A wall leaves the robot where it is.
        leads = np.arange(4 * len(self._cells))[:, None].repeat(4, axis=1)
        ways = ((-1, 0), (0, 1), (1, 0), (0, -1))
        for (row, column), heading in itertools.product(self._cells, range(4)):
            cell, (down, right) = 4 * number[row, column], ways[heading]
            ahead = 4 * number.get((row + down, column + right), number[row, column])
            leads[cell + heading, 1:] = cell + (heading + 3) % 4, cell + (heading + 1) % 4, ahead + heading
        self._costs = _solve(leads, [number[goal] for goal in goals], following=following)

    def cost(self, start: Start) -> int | None:
        """None when it cannot be done."""
        cost = int(self._costs[tuple(4 * self._cells.index(cell) + heading for cell, heading in start)])
        return None if cost >= _FAR else cost


def _solve(leads: NDArray[np.int64], goals: list[int], *, following: bool) -> NDArray[np.int64]:
    """[places, places, ...]: one axis for each robot."""
    team, here = range(len(goals)), np.arange(len(leads)) // 4
    shape = (len(leads),) * len(goals)

    def along(robot: int, values: NDArray[np.int64]) -> NDArray[np.int64]:
        return values.reshape([-1 if axis == robot else 1 for axis in team])

    crowded, arrived = np.zeros(shape, np.bool_), np.ones(shape, np.bool_)
    for robot, other in itertools.combinations(team, 2):
        crowded |= along(robot, here) == along(other, here)
    for robot in team:
        arrived &= along(robot, here) == goals[robot]

    moves: list[tuple[tuple[NDArray[np.int64], ...], NDArray[np.int64]]] = []
    for actions in itertools.product(range(4), repeat=len(goals)):
        after = [leads[:, action] for action in actions]
        spent, stopped = np.zeros(shape, np.int64), crowded.copy()
        for robot, action in enumerate(actions):
            spent += along(robot, ((here != goals[robot]) | (action != 0)).astype(np.int64))
        for robot, other in itertools.permutations(team, 2):
            mine, theirs = along(robot, after[robot] // 4), along(other, after[other] // 4)
            enters = (mine == along(other, here)) & (along(robot, here) != mine)
            # It may enter the cell of another one that leaves it, unless they swap.
            stopped |= (mine == theirs) | (enters & ((theirs == along(robot, here)) if following else True))
        moves.append((tuple(along(k, places) for k, places in enumerate(after)), np.where(stopped, _FAR, spent)))
    costs = np.where(arrived & ~crowded, 0, _FAR)
    while True:
        known = costs
        for after, spent in moves:
            costs = np.minimum(costs, spent + costs[after])
        if np.array_equal(costs, known):
            return costs


@cache
def best(floor: str, *, robots: int | None = None, following: bool = True) -> Joint:
    """The arbiter of one of the drawings, for all its robots or only for the first ones."""
    rows, goals = FLOORS[floor]
    return Joint(WarehouseMap.from_rows(floor, rows), goals[:robots], following=following)


def race(
    name: str, floor: str, starts: int, *, robots: int | None = None, following: bool = True
) -> list[tuple[Start, int | None]]:
    """How the robots of a planner start, drawn at random, and what they spend: None if they do not all arrive."""
    rows, goals = FLOORS[floor]
    goals = goals[:robots]
    rules = Rules(robots=len(goals), open_orders=1, arrivals_per_step=0.0, episode_steps=_STEPS, following=following)
    simulator = SIMULATORS.build(Component(name="reference"))(
        rules, Batch(envs=starts, seed=7), [WarehouseMap.from_rows(floor, rows)]
    )
    out, controller = StepArrays.allocate(starts, rules.robots, rules.sensor_range), build(name)
    simulator.reset(out)
    controller.reset(simulator)
    wanted, state = Goals.allocate(starts, rules.robots), simulator.state
    wanted.task[:], wanted.cell[:] = Task.CHARGE, [simulator.layout.cell(*goal) for goal in goals]
    places: list[Start] = [
        [(simulator.layout.position(cell), heading) for cell, heading in zip(cells, headings, strict=True)]
        for cells, headings in zip(state.cells.tolist(), state.headings.tolist(), strict=True)
    ]
    actions, spent = np.zeros((starts, rules.robots), np.uint8), np.zeros(starts, np.int64)
    for _ in range(_STEPS):
        controller.act(simulator, out, wanted, actions)
        spent += ((state.cells != wanted.cell) | (actions != Action.WAIT)).sum(axis=1)
        moving = actions == Action.FORWARD
        simulator.step(actions, out)
        assert out.events is not None
        assert (out.events[moving] & Event.MOVED).all(), "an advance has been cancelled"
    arrived = (state.cells == wanted.cell).all(axis=1).tolist()
    return [(start, cost if done else None) for start, cost, done in zip(places, spent.tolist(), arrived, strict=True)]
