"""Plays the scenarios of a suite and keeps all that happened in them."""

import time
from collections.abc import Iterator, Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.control import Controller, Dispatcher, Goals
from swarmops.contracts.evaluation import EpisodeTrace, Scenario, Suite
from swarmops.contracts.grid import NONE, Event
from swarmops.contracts.simulation import Simulator, StepArrays

_SIGNED_EVERY: Final = 50  # steps between two digests


def play(simulator: Simulator, dispatcher: Dispatcher, controller: Controller, suite: Suite) -> Iterator[EpisodeTrace]:
    """Play the scenarios that `open_suite` opened, all at once, and yield their traces in order. The same simulator can
    play them as often as anybody wants.

    By the time that the first one comes out they are all complete: the simulator, the dispatcher and the controller can
    go on with something else. `decision_ms` is a latency only when there is one warehouse and one thread.
    """
    played = (simulator.rules, simulator.batch.seed, simulator.batch.demand_seed)
    fingerprints = tuple(floor.fingerprint for floor in simulator.maps)
    if (*played, fingerprints) != (suite.rules, suite.seed, suite.demand_seed, suite.fingerprints):
        raise ValueError(f"this simulator was not opened to play suite {suite.name!r}")
    rules, envs = simulator.rules, simulator.batch.envs
    step, goals = StepArrays.allocate(envs, rules.robots, rules.sensor_range), Goals.allocate(envs, rules.robots)
    for env in range(envs):  # it may have played before, and a suite only has the first episode of each warehouse
        simulator.restart(env, 0)
    simulator.reset(step, np.zeros(envs, np.bool_))  # none of them moves on: this writes what there is to see
    dispatcher.reset(simulator)
    controller.reset(simulator)
    record = _Record(simulator, goals)
    for t in range(rules.episode_steps):
        dispatcher.assign(simulator, goals)
        record.look(t)
        start = time.perf_counter()
        controller.act(simulator, step, goals, record.actions[t])
        record.decision_ms[t] = 1e3 * (time.perf_counter() - start)
        step.events, step.wait = record.events[t], record.wait[t]
        simulator.step(record.actions[t], step)
    dispatcher.assign(simulator, goals)
    record.look(rules.episode_steps)
    yield from [record.trace(env, suite, controller.notes(env)) for env in range(envs)]


class _Record:
    """The episodes of a batch, one row per step. The simulator and the dispatcher write over theirs all the time."""

    def __init__(self, simulator: Simulator, goals: Goals) -> None:
        self._simulator, self._goals = simulator, goals
        steps, shape = simulator.rules.episode_steps, (simulator.batch.envs, simulator.rules.robots)
        self.actions = np.zeros((steps, *shape), np.uint8)
        self.events = np.zeros((steps, *shape), np.uint32)
        self.wait = np.zeros((steps, *shape), np.uint32)
        self.decision_ms = np.zeros(steps, np.float32)
        self._cells = np.zeros((steps + 1, *shape), np.uint16)
        self._headings = np.zeros((steps + 1, *shape), np.uint8)
        self._loads = np.zeros((steps + 1, *shape), np.uint16)
        self._energy = np.zeros((steps + 1, *shape), np.int32)
        self._tasks = np.zeros((steps + 1, *shape), np.uint8)
        self._cells_wanted = np.zeros((steps + 1, *shape), np.uint16)
        self._remaining = np.zeros((steps + 1, *shape), np.uint16)
        self._shelves = simulator.state.shelf_cells.copy()
        self._digests: list[tuple[int, list[int]]] = []

    def look(self, t: int) -> None:
        """What there is before step t, or after the last one."""
        state, goals = self._simulator.state, self._goals
        self._cells[t], self._headings[t], self._loads[t] = state.cells, state.headings, state.loads
        self._energy[t] = state.energy
        self._tasks[t], self._cells_wanted[t], self._remaining[t] = goals.task, goals.cell, goals.remaining
        if t % _SIGNED_EVERY == 0 or t == len(self.actions):
            self._digests.append((t, [self._simulator.digest(env) for env in range(self._simulator.batch.envs)]))

    def trace(self, env: int, suite: Suite, notes: Mapping[str, int]) -> EpisodeTrace:
        simulator = self._simulator
        number = simulator.batch.first_env + env
        floor, shelves = simulator.maps[number % len(simulator.maps)], self._shelves[env]

        def mine(rows: NDArray[Any]) -> NDArray[Any]:
            return rows[:, env].copy()

        return EpisodeTrace(
            scenario=Scenario(
                suite=suite.name,
                split=suite.split,
                map=floor.name,
                map_fingerprint=floor.fingerprint,
                seed=suite.seed,
                demand_seed=suite.demand_seed,
                env=number,
                episode=int(simulator.state.episode[env]),
            ),
            rules=simulator.rules,
            floor=floor,
            layout=simulator.layout,
            cells=mine(self._cells),
            headings=mine(self._headings),
            loads=mine(self._loads),
            energy=mine(self._energy),
            shelf_cells=shelves[shelves != NONE],
            actions=mine(self.actions),
            events=mine(self.events),
            tasks=mine(self._tasks),
            goals=mine(self._cells_wanted),
            remaining=mine(self._remaining),
            orders=self._orders(env),
            rejected=int(simulator.state.rejected[env]),
            decision_ms=self.decision_ms.copy(),
            digests=tuple((t, digests[env]) for t, digests in self._digests),
            notes=dict(notes),
        )

    def _orders(self, env: int) -> NDArray[np.int64]:
        steps, robots = np.nonzero(self.events[:, env] & Event.DELIVERED)
        shelves, waits = self._loads[steps, env, robots], self.wait[steps, env, robots]
        delivered = np.stack([shelves, steps + 1 - waits.astype(np.int64), steps + 1, robots], axis=1)
        pending = self._simulator.orders(env).astype(np.int64)
        return np.concatenate([delivered, np.pad(pending, ((0, 0), (0, 2)), constant_values=-1)])
