"""Many warehouses written in Python, slow and the judge of the other simulators.

`ghost` plays the same game with robots that go through each other: it says what getting in the way costs.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import partial
from typing import Any, Final, TypedDict

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config

from swarmops.contracts.config import Strict
from swarmops.contracts.grid import HEADING_SHIFT, NONE, Cell, Counter, Event, Use
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, SimulatorFactory, StateView, StepArrays, Tie
from swarmops.simulators import SIMULATORS
from swarmops.simulators.limits import check
from swarmops.simulators.thresholds import chance
from swarmops.simulators.warehouse import RULES_VERSION, Robot, Saved, Warehouse, distances

_NEVER: Final = 2**32 - 1  # `shelf_since` of a shelf that nobody has asked for
_RWARE_HEADINGS: Final = np.array([0, 3, 1, 2])  # RWARE counts up, down, left and right


@dataclass(frozen=True, slots=True)
class _State:
    """The arrays of `StateView`."""

    episode: NDArray[np.uint32]
    step: NDArray[np.uint32]
    rejected: NDArray[np.uint32]
    cells: NDArray[np.uint16]
    headings: NDArray[np.uint16]
    loads: NDArray[np.uint16]
    busy: NDArray[np.uint16]
    energy: NDArray[np.int32]
    shelf_cells: NDArray[np.uint16]
    shelf_since: NDArray[np.uint32]
    codes: NDArray[np.uint16]
    counters: NDArray[np.uint32]


@with_config(ConfigDict(extra="forbid"))
class _Copy(TypedDict):
    origin: str
    state: Saved


_COPY: Final = TypeAdapter(_Copy)


class Reference:
    """Steps its warehouses one after another, and copies what they are like to the arrays that everybody reads."""

    rules_version = RULES_VERSION

    def __init__(self, rules: Rules, batch: Batch, maps: Sequence[WarehouseMap], *, solid: bool = True) -> None:
        self.layout = layout = check(rules, batch, maps)
        self.rules, self.batch, self.maps = rules, batch, tuple(maps)
        envs, robots = batch.envs, rules.robots
        shelves = max(int((floor.flags == Cell.STORAGE).sum()) for floor in maps)
        self._memory = _State(
            episode=np.zeros(envs, np.uint32),
            step=np.zeros(envs, np.uint32),
            rejected=np.zeros(envs, np.uint32),
            cells=np.zeros((envs, robots), np.uint16),
            headings=np.zeros((envs, robots), np.uint16),
            loads=np.zeros((envs, robots), np.uint16),
            busy=np.zeros((envs, robots), np.uint16),
            energy=np.zeros((envs, robots), np.int32),
            shelf_cells=np.full((envs, shelves), NONE, np.uint16),
            shelf_since=np.full((envs, shelves), _NEVER, np.uint32),
            codes=np.zeros((envs, layout.height + 2 * layout.border, layout.stride), np.uint16),
            counters=np.zeros((envs, robots, len(Counter)), np.uint32),
        )
        self.state: StateView = _State(**{f.name: _read_only(getattr(self._memory, f.name)) for f in fields(_State)})
        self._like = StepArrays.allocate(envs, robots, rules.sensor_range, rware=True)
        self._dropout = chance(rules.sensor_dropout)
        self._floors = [self._floor(floor) for floor in self.maps]
        self._warehouses = [
            Warehouse(rules, self.maps[env % len(self.maps)], batch, env, solid=solid)
            for env in range(batch.first_env, batch.first_env + envs)
        ]
        self._started = [False] * envs

    def reset(self, out: StepArrays, mask: NDArray[np.bool_] | None = None) -> None:
        self._accept(out)
        chosen = np.ones(self.batch.envs, np.bool_) if mask is None else mask
        _exact("mask", chosen, np.dtype(np.bool_), (self.batch.envs,))
        if not all(started or marked for started, marked in zip(self._started, chosen.tolist(), strict=True)):
            raise RuntimeError("the first `reset` cannot leave out any warehouse")
        for env in np.flatnonzero(chosen).tolist():
            self.restart(env, self._warehouses[env].episode + 1 if self._started[env] else 0)
        self._look(out)

    def restart(self, env: int, episode: int) -> None:
        if not 0 <= episode < 2**32:
            raise ValueError(f"there is no episode {episode}")
        self._warehouse(env).start(episode)
        self._started[env] = True
        self._show(env)

    def step(self, actions: NDArray[np.uint8], out: StepArrays) -> None:
        _exact("actions", actions, np.dtype(np.uint8), (self.batch.envs, self.rules.robots))
        self._accept(out)
        for env, warehouse in enumerate(self._warehouses):
            if not self._started[env]:
                raise RuntimeError(f"warehouse {env} has not started: call `reset`")
            if warehouse.clock == self.rules.episode_steps:
                raise RuntimeError(f"the episode of warehouse {env} is over: call `reset`")
        for env, warehouse in enumerate(self._warehouses):
            warehouse.step(actions[env].tolist())
            self._show(env)
            if out.events is not None:
                out.events[env] = [robot.events for robot in warehouse.robots]
            if out.reward is not None:
                out.reward[env] = [Event.DELIVERED in robot.events for robot in warehouse.robots]
            if out.wait is not None:
                out.wait[env] = [robot.wait for robot in warehouse.robots]
            if out.truncated is not None:
                out.truncated[env] = warehouse.clock == self.rules.episode_steps
        self._look(out)

    def orders(self, env: int) -> NDArray[np.uint32]:
        pending = [(born, shelf) for shelf, orders in enumerate(self._warehouse(env).orders) for born in orders]
        return np.array([(shelf, born) for born, shelf in sorted(pending)], np.uint32).reshape(-1, 2)

    def distances(
        self, goal: int, *, loaded: bool, map_index: int = 0, turns: bool = True, env: int | None = None
    ) -> NDArray[np.uint16]:
        layout = self.layout
        row, column = layout.position(goal)
        if not (0 <= row < layout.height and 0 <= column < layout.width):
            raise ValueError(f"cell {goal} is not on the map")
        if env is None:
            if not 0 <= map_index < len(self.maps):
                raise IndexError(f"there is no map {map_index}")
            floor = self.maps[map_index]
            shelves = {(r, c) for r, c in np.argwhere(floor.flags == Cell.STORAGE).tolist()}
        else:
            floor, shelves = self._warehouse(env).floor, set(self._warehouse(env).resting())
        steps = np.full((layout.height, layout.width, 4), NONE, np.uint16)
        height, width = floor.flags.shape
        if row < height and column < width:
            resting = shelves if loaded else set[tuple[int, int]]()
            steps[:height, :width] = distances(floor, (row, column), resting, turns=turns)
        return steps

    def set_priority(self, keys: NDArray[np.uint32]) -> None:
        if self.rules.tie is not Tie.GIVEN:
            raise ValueError("nobody would read these keys: the rules do not say that the priority is given")
        _exact("keys", keys, np.dtype(np.uint32), (self.batch.envs, self.rules.robots))
        for warehouse, row in zip(self._warehouses, keys.tolist(), strict=True):
            warehouse.priority = row

    def snapshot(self, env: int) -> bytes:
        warehouse = self._warehouse(env)
        body = _COPY.dump_json({"origin": warehouse.origin, "state": warehouse.save()})
        return hashlib.sha256(body).digest() + body

    def restore(self, env: int, data: bytes) -> None:
        warehouse, body = self._warehouse(env), data[32:]
        if hashlib.sha256(body).digest() != data[:32]:
            raise ValueError("this is not the copy of a warehouse, or it has been damaged")
        try:
            copy = _COPY.validate_json(body)
        except ValidationError as error:
            raise ValueError(f"this is not the copy of a warehouse: {error}") from error
        if copy["origin"] != warehouse.origin:
            raise ValueError(
                "the copy comes from other rules, from another map, from other seeds or from another warehouse"
            )
        warehouse.load(copy["state"])
        self._started[env] = True
        self._show(env)

    def digest(self, env: int) -> int:
        return self._warehouse(env).digest()

    def _warehouse(self, env: int) -> Warehouse:
        if not 0 <= env < self.batch.envs:
            raise IndexError(f"there is no warehouse {env} in a batch of {self.batch.envs}")
        return self._warehouses[env]

    def _accept(self, out: StepArrays) -> None:
        """Nothing is written until every array is known to be right."""
        for field in fields(StepArrays):
            array, like = getattr(out, field.name), getattr(self._like, field.name)
            if array is not None:
                _exact(field.name, array, like.dtype, like.shape)
                if not array.flags.writeable:
                    raise ValueError(f"{field.name}: nobody can write in this array")

    def _floor(self, floor: WarehouseMap) -> NDArray[np.uint16]:
        """The codes of an empty map, filled up with walls."""
        layout, (height, width) = self.layout, floor.flags.shape
        codes = np.full((layout.height + 2 * layout.border, layout.stride), Cell.WALL, np.uint16)
        codes[layout.border :, layout.border :][:height, :width] = floor.flags
        return codes

    def _show(self, env: int) -> None:
        memory, layout, warehouse = self._memory, self.layout, self._warehouses[env]
        robots, shelves = warehouse.robots, len(warehouse.shelves)
        memory.episode[env], memory.step[env] = warehouse.episode, warehouse.clock
        memory.rejected[env] = warehouse.rejected
        memory.cells[env] = [layout.cell(*robot.cell) for robot in robots]
        memory.headings[env] = [robot.heading for robot in robots]
        memory.loads[env] = [NONE if robot.load is None else robot.load for robot in robots]
        memory.busy[env] = [robot.busy for robot in robots]
        memory.energy[env] = [robot.energy for robot in robots]
        memory.counters[env] = [robot.totals for robot in robots]
        memory.shelf_cells[env, :shelves] = [layout.cell(*cell) for cell in warehouse.shelves]
        memory.shelf_since[env, :shelves] = [orders[0] if orders else _NEVER for orders in warehouse.orders]

        memory.codes[env] = self._floors[(self.batch.first_env + env) % len(self.maps)]
        codes = memory.codes[env].reshape(-1)
        for cell, orders in zip(memory.shelf_cells[env, :shelves].tolist(), warehouse.orders, strict=True):
            codes[cell] |= Cell.SHELF | (Cell.REQUESTED if orders else 0)
        for robot, cell in zip(robots, memory.cells[env].tolist(), strict=True):
            if not codes[cell] & Cell.ROBOT:  # where several share a cell, the one with the lowest number shows
                loaded = Cell.LOADED if robot.load is not None else 0
                codes[cell] |= Cell.ROBOT | loaded | robot.heading << HEADING_SHIFT

    def _look(self, out: StepArrays) -> None:
        """What each robot sees and what it can do."""
        side = 2 * self.layout.border + 1
        for env, warehouse in enumerate(self._warehouses):
            if out.allowed is not None:
                out.allowed[env] = warehouse.useful()
            for number, robot in enumerate(warehouse.robots):
                row, column = robot.cell
                around = self._memory.codes[env, row : row + side, column : column + side]
                if out.window is not None:
                    out.window[env, number] = self._through_the_sensor(around, warehouse, number)
                if out.rware is not None:
                    out.rware[env, number] = _as_rware(around, robot)

    def _through_the_sensor(self, around: NDArray[np.uint16], warehouse: Warehouse, number: int) -> NDArray[np.uint16]:
        if not self._dropout:
            return around
        draws = warehouse.draws(Use.SENSOR, number * around.size, around.size)
        failed = np.array([draw < self._dropout for draw in draws])
        failed[around.size // 2] = False  # a robot knows what it has underneath
        return np.where(failed.reshape(around.shape), np.uint16(Cell.UNSEEN), around)


def _as_rware(around: NDArray[np.uint16], robot: Robot) -> NDArray[np.float32]:
    """The vector of RWARE 2.0.0, in which a cell without a robot counts as one that looks up."""
    codes = around.ravel()
    row, column = robot.cell
    itself = np.zeros(8, np.float32)
    itself[:3] = column, row, robot.load is not None
    itself[3 + _RWARE_HEADINGS[robot.heading]] = 1
    itself[7] = not codes[codes.size // 2] & Cell.STORAGE
    cells = np.zeros((codes.size, 7), np.float32)
    cells[:, 0] = (codes & Cell.ROBOT) != 0
    cells[np.arange(codes.size), 1 + _RWARE_HEADINGS[codes >> HEADING_SHIFT & 3]] = 1
    cells[:, 5] = (codes & Cell.SHELF) != 0
    cells[:, 6] = (codes & Cell.REQUESTED) != 0
    return np.concatenate([itself, cells.ravel()])


def _exact(name: str, array: NDArray[Any], dtype: np.dtype[Any], shape: tuple[int, ...]) -> None:
    if array.dtype != dtype:
        raise TypeError(f"{name}: it takes an array of {dtype}, and this one is of {array.dtype}")
    if array.shape != shape or not array.flags.c_contiguous:
        raise ValueError(f"{name}: it takes a contiguous array of shape {shape}, and this one has {array.shape}")


def _read_only(array: NDArray[Any]) -> NDArray[Any]:
    view = array.view()
    view.setflags(write=False)
    return view


@SIMULATORS.add("reference", Strict)
def reference(options: Strict) -> SimulatorFactory:
    del options
    return Reference


@SIMULATORS.add("ghost", Strict)
def ghost(options: Strict) -> SimulatorFactory:
    del options
    return partial(Reference, solid=False)
