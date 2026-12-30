"""The only door from the simulator to a policy. `Simulator.step` writes the window and the useful actions; the observer
writes everything else."""

import numpy as np
from numpy.typing import NDArray

from swarmops import _core
from swarmops.contracts.control import BODY, ROUTE, Goals, Observation, ObservationSpec
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.simulation import Simulator, StepArrays
from swarmops.guide import Guide


class Observer:
    def __init__(self, simulator: Simulator, spec: ObservationSpec) -> None:
        reach = simulator.rules.sensor_range
        if spec.sensor_range != reach:
            raise ValueError(
                f"the policy was trained with a sensor of {spec.sensor_range} cells, and this one is of {reach}"
            )
        self._simulator, self._spec = simulator, spec
        self._guide = Guide(simulator) if spec.level > 1 else None
        self._places = spec.level == 3 or spec.coordinates == "absolute"
        batch, robots = simulator.batch, simulator.rules.robots
        self._numbers = np.array([batch.first_env + env for env in range(batch.envs)], np.uint64)
        self._episodes: NDArray[np.uint32] | None = None  # those that `_shown` is for
        self._shown = np.tile(np.arange(1, robots + 1, dtype=np.uint8), (batch.envs, 1))  # what each robot is known by
        steps = np.arange(-reach, reach + 1)
        self._window = np.add.outer(steps * simulator.layout.stride, steps)  # what to add to the cell of a robot
        self._envs = np.arange(batch.envs)

    def attach(self, step: StepArrays) -> Observation:
        """An observation that shares `window` and `allowed` with `step`, and has new arrays for the rest.

        The training loop does without it: it builds its observations over its own pinned memory.
        """
        if step.window is None or step.allowed is None:
            raise ValueError("a policy needs the window and the useful actions: `step` has to have room for both")
        each, cells = step.allowed.shape, self._window.shape
        return Observation(
            window=step.window,
            allowed=step.allowed,
            body=np.zeros((*each, len(BODY)), np.uint8),
            marks=np.zeros((*each, *cells), np.uint8),
            route=None if self._guide is None else np.zeros((*each, len(ROUTE) + self._window.size), np.int8),
            position=np.zeros((*each, 2), np.int16) if self._places else None,
        )

    def complete(self, goals: Goals, observation: Observation) -> None:
        """Fill `body`, `marks` and what the spec asks for: `route` from level 2, `position` when it is read.

        The dispatcher must have written `goals` for this step.
        """
        state, layout, capacity = self._simulator.state, self._simulator.layout, self._simulator.rules.energy.capacity
        cells = state.cells.astype(np.int64)
        observation.body[..., 0] = state.headings
        observation.body[..., 1] = state.loads != NONE
        observation.body[..., 2] = state.energy.astype(np.int64) * 255 // capacity if capacity else 255
        observation.body[..., 3] = np.minimum(state.busy, 255)

        shown, stands = self._marks(), np.zeros((len(cells), state.codes[0].size), np.uint8)
        for robot in reversed(range(cells.shape[1])):  # where several share a cell, the lowest number shows
            stands[self._envs, cells[:, robot]] = shown[:, robot]
        seen = (observation.window & Cell.UNSEEN) == 0
        observation.marks[:] = stands[self._envs[:, None, None, None], cells[..., None, None] + self._window] * seen

        if self._guide is not None:
            if observation.route is None:
                raise ValueError(f"a policy of level {self._spec.level} needs `route`")
            self._guide.write(goals, seen, observation.route)
        if self._places:
            if observation.position is None:
                raise ValueError("this policy needs `position`")
            observation.position[..., 0] = cells // layout.stride - layout.border
            observation.position[..., 1] = cells % layout.stride - layout.border

    def _marks(self) -> NDArray[np.uint8]:
        """[E, A]: drawn again for every episode, unless each robot is known by its number."""
        now = self._simulator.state.episode
        if self._spec.identity == "mark" and (self._episodes is None or (self._episodes != now).any()):
            seed, robots = self._simulator.batch.seed, self._simulator.rules.robots
            self._shown = _core.marks(seed, self._numbers, now.astype(np.uint64), robots)
            self._episodes = now.copy()
        return self._shown
