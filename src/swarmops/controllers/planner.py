"""What the planners written in C++ share: the arrays that they read and the warehouses that they remember."""

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from swarmops import _planning
from swarmops.contracts.control import Goals, Level, Weights
from swarmops.contracts.simulation import Simulator, StepArrays

NOTES: Final = ("failed_plans", "inherited_steps", "opened_nodes")

type Clock = NDArray[np.uint32]
type Codes = NDArray[np.uint16]
type Scene = tuple[Clock, Clock, Codes, Codes, Codes, Codes, NDArray[np.int32], Codes]


def team(simulator: Simulator, method: str, **settings: Any) -> _planning.Team:
    """The native planners for the warehouses of a simulator."""
    rules, batch, layout, energy = simulator.rules, simulator.batch, simulator.layout, simulator.rules.energy
    numbers = [(batch.first_env + env) % len(simulator.maps) for env in range(batch.envs)]
    played = sorted(set(numbers))  # a batch may play a few of the maps of a long list, and each one has its tables
    costs = (energy.move, energy.move_loaded, energy.turn, energy.toggle) if energy.capacity else (0, 0, 0, 0)
    return _planning.Team(
        maps=[np.ascontiguousarray(simulator.maps[number].flags) for number in played],
        layout=(layout.height, layout.width, layout.border),
        map_of=[played.index(number) for number in numbers],
        robots=rules.robots,
        following=rules.following,
        lift_steps=rules.lift_steps,
        service_steps=rules.service_steps,
        costs=costs,
        seed=batch.seed,
        first_env=batch.first_env,
        threads=batch.threads,
        method=method,
        **settings,
    )


def scene(simulator: Simulator) -> Scene:
    """What the native planners read of a state, in their order. Each array in one piece: a simulator may lend the
    memory of its warehouses, which has other things in between."""
    state, whole = simulator.state, np.ascontiguousarray
    clock = whole(state.episode), whole(state.step)
    robots = whole(state.cells), whole(state.headings), whole(state.loads), whole(state.busy), whole(state.energy)
    return *clock, *robots, whole(state.codes)


class Native:
    """Whoever moves the robots with a native planner. It remembers the warehouses of one simulator."""

    level = Level.GLOBAL

    def __init__(self, method: str, **settings: Any) -> None:
        self._method, self._settings = method, settings
        self._simulator: Simulator | None = None
        self._team: _planning.Team | None = None

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        self.team_for(simulator).reset(mask)

    def team_for(self, simulator: Simulator) -> _planning.Team:
        if self._team is None or self._simulator is not simulator:
            self._simulator, self._team = simulator, team(simulator, self._method, **self._settings)
        return self._team


class Planner(Native):
    """A native planner as a controller."""

    weights: Weights | None = None

    def __init__(self, method: str, notes: Sequence[str] = NOTES, **settings: Any) -> None:
        super().__init__(method, **settings)
        self._notes = frozenset(notes)

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        self.team_for(simulator).act(*scene(simulator), goals.task, goals.cell, actions)

    def notes(self, env: int) -> Mapping[str, int]:
        if self._team is None:
            return {}
        return {name: count for name, count in zip(NOTES, self._team.notes(env), strict=True) if name in self._notes}
