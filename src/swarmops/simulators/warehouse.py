"""One warehouse and the rules of its game, told slowly and one by one. When two simulators disagree, this one is right.

It takes nothing from the native code: its random numbers are NumPy's, its distances come from relaxation and its
conflicts from their definition.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Final, TypedDict

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from swarmops.contracts.grid import NONE, Action, Cell, Counter, Event, Heading, Use
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Tie
from swarmops.simulators.thresholds import chance, poisson

RULES_VERSION: Final = 1  # goes up when the same inputs give another episode

type Place = tuple[int, int]  # row and column
type Count = Annotated[int, Field(ge=0, lt=2**32)]
type Totals = Annotated[list[Count], Field(min_length=len(Counter), max_length=len(Counter))]

_MASK: Final = 2**64 - 1
_DOMAIN: Final = 0x537761726D4F7073  # "SwarmOps", the second word of the key of every draw
_DEMAND: Final = frozenset({Use.REQUEST, Use.ARRIVALS, Use.SHELF})  # what the seed of the demand decides
_AHEAD: Final = ((-1, 0), (0, 1), (1, 0), (0, -1))  # by heading

# A step counts in the column of the first event that it had, and in WAITED or in one of the MOVED if it had none.
_OUTCOMES: Final = (
    (Event.BUSY, Counter.BUSY),
    (Event.DEPLETED, Counter.DEPLETED),
    (Event.TURNED, Counter.TURNED),
    (Event.LIFTED, Counter.TOGGLED),
    (Event.STOWED, Counter.TOGGLED),
    (Event.HIT_WALL, Counter.HIT_WALL),
    (Event.HIT_SHELF, Counter.HIT_SHELF),
    (Event.LOST_RACE, Counter.LOST_RACE),
    (Event.SWAP, Counter.SWAP),
    (Event.QUEUED, Counter.QUEUED),
    (Event.DRAGGED, Counter.DRAGGED),
)


_NOTHING: Final = Event(0)


@dataclass(slots=True)
class Robot:
    cell: Place
    heading: Heading
    energy: int
    load: int | None = None  # the shelf that it carries
    busy: int = 0  # steps left without obeying
    totals: Totals = field(default_factory=lambda: [0] * len(Counter))
    # Of its last step, and out of the copies: the next one begins by forgetting them.
    events: Annotated[Event, Field(exclude=True)] = field(default=_NOTHING, init=False)
    wait: Annotated[int, Field(exclude=True)] = field(default=0, init=False)  # of the order that it delivered, in steps


class Saved(TypedDict):
    """All that changes in a warehouse during an episode."""

    episode: Count
    clock: Count
    drawn: Count
    created: Count
    delivered: Count
    rejected: Count
    robots: list[Robot]
    shelves: list[Place]
    orders: list[list[Count]]


class Warehouse:
    """Its state is in plain sight, so that a test can put it in any situation.

    With `solid=False` robots go through each other, but not through walls or, when they are loaded, resting shelves.
    """

    robots: list[Robot]
    shelves: list[Place]  # where each one is; a lifted one is where its robot is
    orders: list[list[int]]  # of each shelf, the step in which each pending order appeared, oldest first
    episode: int
    clock: int  # steps played
    drawn: int  # places of the sequence of requests already used; after number 2**32 - 1 comes the first again
    created: int
    delivered: int
    rejected: int

    def __init__(self, rules: Rules, floor: WarehouseMap, batch: Batch, env: int, *, solid: bool = True) -> None:
        self.rules, self.floor = rules, floor
        self.priority = [0] * rules.robots  # for Tie.GIVEN
        self._seed, self._demand_seed, self._env, self._solid = batch.seed, batch.demand_seed, env, solid
        self._fault = chance(rules.fault_probability)
        self._arrivals = None if rules.arrivals_per_step is None else poisson(rules.arrivals_per_step)
        rows = enumerate(floor.flags.tolist())
        # Where a robot may stand, in reading order. Everything else is wall.
        self._marks: dict[Place, int] = {(r, c): m for r, row in rows for c, m in enumerate(row) if m != Cell.WALL}
        self.start(0)

    def start(self, episode: int) -> None:
        """Every shelf in its place, and the robots wherever this episode puts them."""
        self.episode, self.clock = episode, 0
        self.drawn = self.created = self.delivered = self.rejected = 0
        self.shelves = [cell for cell, mark in self._marks.items() if mark == Cell.STORAGE]
        self.orders = [[] for _ in self.shelves]
        self.robots = []
        free = list(self._marks)
        for number in range(self.rules.robots):  # a shuffle that stops when every robot has its cell
            other = number + _below(self.draw(Use.START, number), len(free) - number)
            free[number], free[other] = free[other], free[number]
            heading = Heading(_below(self.draw(Use.HEADING, number), 4))
            self.robots.append(Robot(free[number], heading, self.rules.energy.capacity))
        if self._arrivals is None:
            for _ in range(self.rules.open_orders):
                self._open(self._request(), born=0)

    # --- a step -------------------------------------------------------------------------------------------------------

    def step(self, actions: Sequence[int]) -> None:
        """The order of the phases is part of the rules."""
        resting = self.resting()
        tried: list[Action] = []
        wanted: dict[int, Place] = {}  # cells that the robots try to enter
        for number, action in enumerate(actions):
            robot = self.robots[number]
            tried.append(self._listen(number, action))
            if tried[number] is Action.FORWARD:
                robot.events |= self._stopped_by(robot, resting)
                if not robot.events & (Event.HIT_WALL | Event.HIT_SHELF):
                    wanted[number] = _ahead(robot)

        for number in self._settle(wanted):  # all at once: `wanted` says where everybody goes
            robot = self.robots[number]
            robot.cell = wanted[number]
            robot.events |= Event.MOVED
            if robot.load is not None:
                self.shelves[robot.load] = robot.cell

        for robot, action in zip(self.robots, tried, strict=True):
            loaded = robot.load is not None
            self._work(robot, action, resting)
            self._pay(robot, action, loaded=loaded)

        self._deliver()
        if self._arrivals is not None:
            self._receive(self._arrivals)
        self.clock += 1
        for robot in self.robots:
            _count(robot)

    def _listen(self, number: int, action: int) -> Action:
        """What the robot tries: it does not obey while it is busy, broken down or out of energy."""
        robot = self.robots[number]
        robot.events, robot.wait = _NOTHING, 0
        if action not in Action:
            action, robot.events = Action.WAIT, Event.INVALID
        if self._fault and not robot.busy and self.draw(Use.FAULT, number) < self._fault:
            robot.busy = self.rules.fault_steps
            robot.events |= Event.FAULT
        if robot.busy:
            robot.busy -= 1
            robot.events |= Event.BUSY
            return Action.WAIT
        if not self._affords(robot, Action(action)):
            robot.events |= Event.DEPLETED
            return Action.WAIT
        return Action(action)

    def _stopped_by(self, robot: Robot, resting: Mapping[Place, int]) -> Event:
        """What the map puts in front of the robot, whoever else is there."""
        if _ahead(robot) not in self._marks:
            return Event.HIT_WALL
        return Event.HIT_SHELF if robot.load is not None and _ahead(robot) in resting else _NOTHING

    def _settle(self, wanted: dict[int, Place]) -> set[int]:
        """Who enters the cell that it wants. Whoever does not is told why."""
        if not self._solid:
            return set(wanted)
        following = self.rules.following
        standing = {robot.cell: number for number, robot in enumerate(self.robots)}
        rings = {number: _ring(number, wanted, standing) for number in wanted}
        moving = {number for number, ring in rings.items() if len(ring) > 2 and following}
        tie = self.draw(Use.TIE) if self.rules.tie is Tie.RANDOM and len(set(wanted.values())) < len(wanted) else 0

        def queue(number: int) -> int:
            """How many would advance if this one did, itself included."""
            behind = [other for other, cell in wanted.items() if cell == self.robots[number].cell]
            return 1 + max(map(queue, behind), default=0)

        def rank(number: int) -> tuple[int, int, int]:
            keys = {Tie.INDEX: number, Tie.GIVEN: self.priority[number], Tie.RANDOM: _mix(tie, number)}
            return -queue(number), keys[self.rules.tie], number

        for cell in {cell for cell in wanted.values() if cell not in standing}:
            free = cell
            while rivals := [number for number, goal in wanted.items() if goal == free]:
                winner = min(rivals, key=rank) if len(rivals) > 1 else rivals[0]
                moving.add(winner)
                if not following:
                    break
                free = self.robots[winner].cell  # and now somebody can enter the one that it leaves

        entered = {wanted[number] for number in moving}
        for number in wanted.keys() - moving:
            if len(rings[number]) == 2:
                reason = Event.SWAP
            elif wanted[number] in entered:
                reason = Event.LOST_RACE
            else:
                reason = Event.DRAGGED if following and standing[wanted[number]] in wanted else Event.QUEUED
            self.robots[number].events |= reason
        return moving

    def _work(self, robot: Robot, action: Action, resting: dict[Place, int]) -> None:
        if action in (Action.LEFT, Action.RIGHT):
            robot.heading = Heading((robot.heading + (1 if action is Action.RIGHT else 3)) % 4)
            robot.events |= Event.TURNED
        elif action is Action.TOGGLE and self._can_toggle(robot, resting):
            if robot.load is None:
                robot.load = resting.pop(robot.cell)
                robot.events |= Event.LIFTED
            else:
                resting[robot.cell], robot.load = robot.load, None
                robot.events |= Event.STOWED
            robot.busy = self.rules.lift_steps - 1

    def _can_toggle(self, robot: Robot, resting: Mapping[Place, int]) -> bool:
        if robot.load is None:
            return robot.cell in resting
        return self._marks[robot.cell] == Cell.STORAGE and robot.cell not in resting

    def _pay(self, robot: Robot, action: Action, *, loaded: bool) -> None:
        """A robot that could not advance has waited. A lift without effect has gone up all the same."""
        energy = self.rules.energy
        if not energy.capacity:
            return
        done = Action.WAIT if action is Action.FORWARD and Event.MOVED not in robot.events else action
        spent = min(self._cost(done, loaded=loaded), robot.energy)
        gained = 0
        if action is Action.WAIT and self._marks[robot.cell] == Cell.CHARGER:
            gained = min(energy.charge, energy.capacity - robot.energy + spent)
            robot.events |= Event.CHARGING
        robot.energy += gained - spent
        robot.totals[Counter.ENERGY_SPENT] += spent
        robot.totals[Counter.ENERGY_CHARGED] += gained

    def _affords(self, robot: Robot, action: Action) -> bool:
        if action is Action.WAIT or not self.rules.energy.capacity:
            return True
        return robot.energy >= self._cost(action, loaded=robot.load is not None)

    def _cost(self, action: Action, *, loaded: bool) -> int:
        energy = self.rules.energy
        return {
            Action.WAIT: energy.wait,
            Action.FORWARD: energy.move_loaded if loaded else energy.move,
            Action.LEFT: energy.turn,
            Action.RIGHT: energy.turn,
            Action.TOGGLE: energy.toggle,
        }[action]

    # --- orders -------------------------------------------------------------------------------------------------------

    def _deliver(self) -> None:
        """Each station, in reading order, takes the oldest order of the shelf that it has in front."""
        for robot in sorted(self.robots, key=lambda robot: robot.cell):
            if self._marks[robot.cell] != Cell.STATION or robot.load is None or robot.busy:
                continue
            if orders := self.orders[robot.load]:
                # The next request is drawn while the shelf still has its order: it cannot be asked for again at once.
                request = self._request() if self._arrivals is None else None
                robot.wait = self.clock + 1 - orders.pop(0)
                robot.busy = self.rules.service_steps
                robot.events |= Event.DELIVERED
                self.delivered += 1
                if request is not None:
                    self._open(request, born=self.clock + 1)

    def _receive(self, thresholds: Sequence[int]) -> None:
        """New orders of an open loop. Whatever the robots do, the same ones come in."""
        draw = self.draw(Use.ARRIVALS)
        for k in range(sum(draw >= threshold for threshold in thresholds)):
            shelf = _below(self.draw(Use.SHELF, k), len(self.shelves))
            if sum(map(len, self.orders)) < self.rules.open_orders:
                self._open(shelf, born=self.clock + 1)
            else:
                self.created += 1
                self.rejected += 1

    def _open(self, shelf: int, *, born: int) -> None:
        self.orders[shelf].append(born)
        self.created += 1

    def _request(self) -> int:
        """The next shelf of the sequence of this episode, skipping those that cannot be asked for now."""
        lifted = set[int | None]() if self.rules.reissue_lifted else {robot.load for robot in self.robots}
        while True:
            shelf = _below(self.draw(Use.REQUEST, self.drawn), len(self.shelves))
            self.drawn = (self.drawn + 1) % 2**32
            if not self.orders[shelf] and shelf not in lifted:
                return shelf

    # --- questions ----------------------------------------------------------------------------------------------------

    def draw(self, use: Use, index: int = 0) -> int:
        """64 random bits that depend on what they are for, and not on what has been drawn before."""
        return self.draws(use, index, 1)[0]

    def draws(self, use: Use, first: int, count: int) -> list[int]:
        """Those of `count` indices in a row. Each block of the generator holds four."""
        key = (self._demand_seed if use in _DEMAND else self._seed) | _DOMAIN << 64
        step = 0 if use is Use.REQUEST else self.clock
        words = step | self.episode << 64 | self._env << 128 | use << 224
        bits: list[int] = []
        for block in range(first // 4, (first + count + 3) // 4):
            counter = ((words | block << 192) - 1) % 2**256  # NumPy adds one before it draws
            bits += np.random.Philox(key=key, counter=counter).random_raw(4).tolist()
        return bits[first % 4 :][:count]

    def useful(self) -> list[int]:
        """Of each robot, the actions that would do something if nobody got in the way: bit k stands for action k."""
        resting, masks = self.resting(), list[int]()
        for robot in self.robots:
            works = {
                Action.WAIT: True,
                Action.FORWARD: not self._stopped_by(robot, resting),
                Action.LEFT: True,
                Action.RIGHT: True,
                Action.TOGGLE: self._can_toggle(robot, resting),
            }
            options = [action for action, does in works.items() if does and self._affords(robot, action)]
            masks.append(sum(1 << action for action in options) if not robot.busy else 1 << Action.WAIT)
        return masks

    def resting(self) -> dict[Place, int]:
        """The shelves on the floor, by cell."""
        lifted = {robot.load for robot in self.robots}
        return {cell: shelf for shelf, cell in enumerate(self.shelves) if shelf not in lifted}

    def digest(self) -> int:
        """The order of the values is part of the rules too: every simulator has to give the same number."""
        value = _mix(0, self.clock)
        for robot in self.robots:
            load = 0 if robot.load is None else robot.load + 1
            value = _mix(value, _packed(robot.cell) | robot.heading << 32 | load << 40)
            value = _mix(value, robot.energy | robot.busy << 32)
        for cell, orders in zip(self.shelves, self.orders, strict=True):
            # With how many there are: without it, an order could pass for the cell of the next shelf.
            value = _mix(value, _packed(cell) | len(orders) << 32)
            for born in orders:
                value = _mix(value, 1 + born)
        value = _mix(value, self.created | self.delivered << 32)
        value = _mix(value, self.rejected | sum(map(len, self.orders)) << 32)
        return _mix(value, self.drawn)

    # --- copies -------------------------------------------------------------------------------------------------------

    @property
    def origin(self) -> str:
        """What a copy has to share with a warehouse to go on in it."""
        game = [RULES_VERSION, self._solid, self.rules.fingerprint(), self.floor.fingerprint]
        return hashlib.sha256(json.dumps([*game, self._seed, self._demand_seed, self._env]).encode()).hexdigest()

    def save(self) -> Saved:
        return {
            "episode": self.episode,
            "clock": self.clock,
            "drawn": self.drawn,
            "created": self.created,
            "delivered": self.delivered,
            "rejected": self.rejected,
            "robots": self.robots,
            "shelves": self.shelves,
            "orders": self.orders,
        }

    def load(self, saved: Saved) -> None:
        """Go on from there, unless it breaks something that holds in every state of this warehouse."""
        if mistake := self._mistake(saved):
            raise ValueError(f"the copy cannot be from a warehouse: {mistake}")
        for name, value in saved.items():
            setattr(self, name, value)

    def _mistake(self, saved: Saved) -> str | None:
        rules, clock, robots, shelves = self.rules, saved["clock"], saved["robots"], saved["shelves"]
        loads = {robot.load: robot.cell for robot in robots if robot.load is not None}
        resting = [cell for shelf, cell in enumerate(shelves) if shelf not in loads]
        orders = [born for shelf in saved["orders"] for born in shelf]
        longest = max(rules.lift_steps - 1, rules.service_steps, rules.fault_steps - 1)
        created, rejected = saved["created"], saved["rejected"]
        if self._arrivals is None:  # always as many, and each for another shelf
            as_many = len(orders) == rules.open_orders == sum(map(bool, saved["orders"]))
            of_its_loop = as_many and not rejected
        else:
            most = clock * len(self._arrivals)
            of_its_loop = len(orders) <= rules.open_orders and not saved["drawn"] and rejected <= most
        checks = {
            "its robots or its shelves are not as many": (len(robots), len(shelves), len(saved["orders"]))
            == (rules.robots, len(self.shelves), len(self.shelves)),
            "a robot is where it cannot be": all(robot.cell in self._marks for robot in robots)
            and (not self._solid or len({robot.cell for robot in robots}) == len(robots)),
            "a robot has too much energy, or too little": all(0 <= r.energy <= rules.energy.capacity for r in robots),
            "a robot is busy for too long": all(0 <= robot.busy <= longest for robot in robots),
            "a shelf is not with its robot": len(loads) == sum(robot.load is not None for robot in robots)
            and all(0 <= shelf < len(shelves) and shelves[shelf] == cell for shelf, cell in loads.items()),
            "a shelf rests where it cannot": len(set(resting)) == len(resting)
            and all(self._marks.get(cell) == Cell.STORAGE for cell in resting)
            and not (self._solid and set(resting) & set(loads.values())),
            "the clock is wrong": clock <= rules.episode_steps,
            "the totals of a robot do not add up": all(self._adds_up(robot, clock) for robot in robots),
            "the orders do not add up": created == saved["delivered"] + rejected + len(orders)
            and saved["delivered"] == sum(robot.totals[Counter.DELIVERED] for robot in robots)
            and all(shelf == sorted(shelf) for shelf in saved["orders"])
            and max(orders, default=0) <= clock,
            "the orders are not those of its loop": of_its_loop,
        }
        return next((mistake for mistake, holds in checks.items() if not holds), None)

    def _adds_up(self, robot: Robot, clock: int) -> bool:
        """Whether each step has counted in one column, and the energy is what was left of it."""
        energy, (delivered, *steps, spent, charged) = self.rules.energy, robot.totals
        return (
            sum(steps) == clock
            and delivered <= clock
            and charged <= clock * energy.charge
            and robot.energy == energy.capacity - spent + charged
        )


def distances(floor: WarehouseMap, goal: Place, resting: set[Place], *, turns: bool) -> NDArray[np.uint16]:
    """[height, width, 4]: actions left to reach the goal, or cells without `turns`; NONE where there is no way.

    It lowers its estimates until none of them changes: slow, and nothing to do with a breadth-first search.
    """
    far = 2**30
    height, width = floor.flags.shape
    inside = floor.flags != Cell.WALL
    enters = inside.copy()
    for cell in resting - {goal}:
        enters[cell] = False
    steps = np.full((height, width, 4), far)
    if inside[goal]:
        steps[goal] = 0
    while True:
        known = steps.copy()
        if turns:
            steps = np.minimum(steps, 1 + np.minimum(np.roll(steps, 1, axis=-1), np.roll(steps, -1, axis=-1)))
        else:
            steps = np.repeat(steps.min(axis=-1, keepdims=True), 4, axis=-1)
        beyond = np.pad(np.where(enters[..., None], steps, far), ((1, 1), (1, 1), (0, 0)), constant_values=far)
        for heading, (down, right) in enumerate(_AHEAD):
            ahead = beyond[1 + down : 1 + down + height, 1 + right : 1 + right + width, heading]
            steps[..., heading] = np.minimum(steps[..., heading], ahead + 1)
        steps[~inside] = far
        if np.array_equal(steps, known):
            return np.where(steps < NONE, steps, NONE).astype(np.uint16)


def _ahead(robot: Robot) -> Place:
    down, right = _AHEAD[robot.heading]
    return robot.cell[0] + down, robot.cell[1] + right


def _ring(number: int, wanted: dict[int, Place], standing: dict[Place, int]) -> list[int]:
    """The robots that want each the cell of the next one, in a circle that goes through this one."""
    path = [number]
    while (blocker := standing.get(wanted[path[-1]])) in wanted and blocker not in path:
        path.append(blocker)
    return path if blocker == number else []


def _count(robot: Robot) -> None:
    moved = Counter.MOVED_EMPTY if robot.load is None else Counter.MOVED_LOADED
    otherwise = moved if Event.MOVED in robot.events else Counter.WAITED
    robot.totals[next((column for event, column in _OUTCOMES if event in robot.events), otherwise)] += 1
    robot.totals[Counter.DELIVERED] += Event.DELIVERED in robot.events


def _below(bits: int, limit: int) -> int:
    """A number under the limit out of 64 random bits."""
    return bits * limit >> 64


def _mix(state: int, value: int) -> int:
    """Take one more value into a hash of 64 bits, with the constants of SplitMix64."""
    state ^= (value + 0x9E3779B97F4A7C15) & _MASK
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & _MASK
    return state ^ (state >> 31)


def _packed(cell: Place) -> int:
    """Row and column, because a cell number would depend on the size of the other maps of the batch."""
    return cell[0] << 16 | cell[1]
