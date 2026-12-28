"""Episodes to look at afterwards: random games played with a purpose and a little noise."""

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray
from strategies import Game

from swarmops.contracts.config import Component
from swarmops.contracts.control import Controller, Goals
from swarmops.contracts.evaluation import EpisodeTrace, Suite
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Simulator, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play
from swarmops.simulators import SIMULATORS


class Restless:
    """Robots that do not look at each other get stuck very soon. These ones do something else one step out of eight."""

    def __init__(self) -> None:
        self._other = CONTROLLERS.build(Component(name="uncoordinated"))
        self.level, self.weights = self._other.level, self._other.weights

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        self._other.reset(simulator, mask)

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        self._other.act(simulator, step, goals, actions)
        for env, row in enumerate(actions):  # the noise of a warehouse does not depend on the batch either
            random = np.random.default_rng([simulator.batch.first_env + env, int(simulator.state.step[env])])
            row[:] = np.where(random.random(len(row)) < 1 / 8, random.integers(0, 5, len(row)), row)

    def notes(self, env: int) -> Mapping[str, int]:
        return {"warehouse": env}


def open_game(game: Game) -> tuple[Simulator, Suite]:
    """The simulator of a game, and the suite that it would belong to."""
    maps = [WarehouseMap(f"plan-{k}", floor.flags) for k, floor in enumerate(game.maps)]
    suite = Suite(
        name="random",
        split="demo",
        maps=tuple(floor.name for floor in maps),
        fingerprints=tuple(floor.fingerprint for floor in maps),
        rules=game.rules,
        episodes_per_map=game.batch.envs,
        first_env=game.batch.first_env,
        seed=game.batch.seed % 2**53,
        demand_seed=game.batch.demand_seed % 2**53,
    )
    batch = Batch(game.batch.envs, suite.first_env, suite.seed, suite.demand_seed)
    return SIMULATORS.build(Component(name="reference"))(suite.rules, batch, maps), suite


def record(game: Game, controller: Callable[[], Controller] = Restless) -> list[EpisodeTrace]:
    simulator, suite = open_game(game)
    return list(play(simulator, DISPATCHERS.build(Component(name="nearest")), controller(), suite))


def first_difference(trace: EpisodeTrace, simulator: str = "reference") -> int | None:
    """Play the actions again, alone and with nothing but what the trace says: at which step the digests differ."""
    scenario = trace.scenario
    batch = Batch(first_env=scenario.env, seed=scenario.seed, demand_seed=scenario.demand_seed)
    warehouse = SIMULATORS.build(Component(name=simulator))(trace.rules, batch, [trace.floor])
    warehouse.restart(0, scenario.episode)
    wanted: Mapping[int, int] = dict(trace.digests)
    for t in range(len(trace.actions) + 1):
        if t in wanted and warehouse.digest(0) != wanted[t]:
            return t
        if t < len(trace.actions):
            warehouse.step(trace.actions[t : t + 1], StepArrays())
    return None
