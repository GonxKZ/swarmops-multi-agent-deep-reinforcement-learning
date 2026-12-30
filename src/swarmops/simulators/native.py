"""The simulator for daily use: the engine of cpp/engine, which plays many warehouses at once.

The rules are in C++, and here is what goes around them: thresholds, copies and arrays.
"""

import hashlib
import json
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmops import _engine
from swarmops.contracts.config import Strict
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, SimulatorFactory, StateView, StepArrays
from swarmops.simulators import SIMULATORS
from swarmops.simulators.arrays import State
from swarmops.simulators.limits import check
from swarmops.simulators.thresholds import chance, poisson

_HASH: Final = hashlib.sha256().digest_size


class Native:
    """A copy is the hash of all that follows, that of the game which it belongs to, and the numbers of the engine."""

    rules_version = _engine.RULES_VERSION

    def __init__(self, rules: Rules, batch: Batch, maps: Sequence[WarehouseMap]) -> None:
        self.layout = layout = check(rules, batch, maps)
        self.rules, self.batch, self.maps = rules, batch, tuple(maps)
        self._engine = engine = _engine.Engine(
            [floor.flags for floor in self.maps],
            height=layout.height,
            width=layout.width,
            rules=_engine.Rules(
                robots=rules.robots,
                open_orders=rules.open_orders,
                arrivals=None if rules.arrivals_per_step is None else poisson(rules.arrivals_per_step),
                reissue_lifted=rules.reissue_lifted,
                episode_steps=rules.episode_steps,
                sensor_range=rules.sensor_range,
                following=rules.following,
                tie=_engine.Tie[rules.tie.name],
                energy=_engine.Energy(**rules.energy.model_dump()),
                lift_steps=rules.lift_steps,
                service_steps=rules.service_steps,
                fault=chance(rules.fault_probability),
                fault_steps=rules.fault_steps,
                dropout=chance(rules.sensor_dropout),
            ),
            batch=_engine.Batch(
                envs=batch.envs,
                first_env=batch.first_env,
                seed=batch.seed,
                demand_seed=batch.demand_seed,
                threads=batch.threads,
            ),
        )
        self.state: StateView = State(
            episode=engine.episode,
            step=engine.clock,
            rejected=engine.rejected,
            cells=engine.cells,
            headings=engine.headings,
            loads=engine.loads,
            busy=engine.busy,
            energy=engine.energy,
            shelf_cells=engine.shelf_cells,
            shelf_since=engine.shelf_since,
            codes=engine.codes,
            counters=engine.counters,
        )
        game = [_engine.RULES_VERSION, rules.fingerprint(), batch.seed, batch.demand_seed]
        self._games = [json.dumps([*game, floor.fingerprint]).encode() for floor in self.maps]

    def reset(self, out: StepArrays, mask: NDArray[np.bool_] | None = None) -> None:
        self._engine.reset(mask, out.window, out.allowed, out.events, out.reward, out.wait, out.truncated, out.rware)

    def step(self, actions: NDArray[np.uint8], out: StepArrays) -> None:
        self._engine.step(actions, out.window, out.allowed, out.events, out.reward, out.wait, out.truncated, out.rware)

    def restart(self, env: int, episode: int) -> None:
        if not 0 <= episode < 2**32:
            raise ValueError(f"there is no episode {episode}")
        self._engine.restart(env, episode)

    def orders(self, env: int) -> NDArray[np.uint32]:
        return self._engine.orders(env)

    def distances(
        self, goal: int, *, loaded: bool, map_index: int = 0, turns: bool = True, env: int | None = None
    ) -> NDArray[np.uint16]:
        return self._engine.distances(goal, loaded=loaded, map_index=map_index, turns=turns, env=env)

    def set_priority(self, keys: NDArray[np.uint32]) -> None:
        self._engine.set_priority(keys)

    def snapshot(self, env: int) -> bytes:
        body = self._origin(env) + self._engine.snapshot(env)
        return hashlib.sha256(body).digest() + body

    def restore(self, env: int, data: bytes) -> None:
        origin, body = self._origin(env), data[_HASH:]
        if hashlib.sha256(body).digest() != data[:_HASH]:
            raise ValueError("this is not the copy of a warehouse, or it has been damaged")
        if body[:_HASH] != origin:
            raise ValueError(
                "the copy comes from other rules, from another map, from other seeds or from another warehouse"
            )
        self._engine.restore(env, body[_HASH:])

    def digest(self, env: int) -> int:
        return self._engine.digest(env)

    def _origin(self, env: int) -> bytes:
        """What a copy has to share with a warehouse to go on in it."""
        if not 0 <= env < self.batch.envs:
            raise IndexError(f"there is no warehouse {env} in a batch of {self.batch.envs}")
        number = self.batch.first_env + env
        return hashlib.sha256(self._games[number % len(self.maps)] + number.to_bytes(8)).digest()


@SIMULATORS.add("native", Strict)
def native(options: Strict) -> SimulatorFactory:
    del options
    return Native
