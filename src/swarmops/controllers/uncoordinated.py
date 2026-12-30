"""What happens when nobody gives way: the floor for every method of coordination."""

from collections.abc import Mapping
from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.config import Strict
from swarmops.contracts.control import Goals, Level, Weights
from swarmops.contracts.grid import NONE, Action, Cell, Task
from swarmops.contracts.simulation import Simulator, StepArrays
from swarmops.controllers import CONTROLLERS
from swarmops.routes import Routes

_MOVES: Final = np.array([Action.FORWARD, Action.LEFT, Action.RIGHT], np.uint8)  # in this order when they are as good


@CONTROLLERS.add("uncoordinated", Strict)
class Uncoordinated:
    """Each robot takes its own shortest way, turns included, and does not look at the others.

    The rules of the warehouse stop it before it crashes, and nothing else does: two robots that meet face to face in a
    narrow aisle stay there for the rest of the episode.
    """

    level = Level.GLOBAL
    weights: Weights | None = None

    def __init__(self, options: Strict) -> None:
        del options
        self._simulator: Simulator | None = None
        self._routes: Routes | None = None

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        """There is nothing to forget."""

    def notes(self, env: int) -> Mapping[str, int]:
        return {}

    def act(self, simulator: Simulator, step: StepArrays, goals: Goals, actions: NDArray[np.uint8]) -> None:
        if self._routes is None or self._simulator is not simulator:
            self._simulator, self._routes = simulator, Routes(simulator)
        state, stride = simulator.state, simulator.layout.stride
        cells, headings, loaded = state.cells.astype(np.int64), state.headings.astype(np.int64), state.loads != NONE
        ahead = cells + np.array([-stride, 1, stride, -1])[headings]
        there = np.take_along_axis(state.codes.reshape(len(cells), -1), ahead, axis=1)
        # A loaded robot goes around the places of the shelves, but for the one where it is going to leave its own.
        enters = (there & Cell.WALL == 0) & (~loaded | (there & Cell.STORAGE == 0) | (ahead == goals.cell))

        left = self._routes.steps(goals.cell, loaded, cells, headings)
        ways = [
            np.where(enters, self._routes.steps(goals.cell, loaded, ahead, headings), NONE),
            self._routes.steps(goals.cell, loaded, cells, (headings + 3) % 4),
            self._routes.steps(goals.cell, loaded, cells, (headings + 1) % 4),
        ]
        lifts = (goals.task == Task.FETCH) | (goals.task == Task.STOW)
        actions[:] = _MOVES[np.argmin(ways, axis=0)]
        actions[left == 0] = np.where(lifts, Action.TOGGLE, Action.WAIT)[left == 0]
        actions[left == NONE] = Action.WAIT
