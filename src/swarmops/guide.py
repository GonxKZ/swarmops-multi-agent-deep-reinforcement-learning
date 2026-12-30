"""How to get from a robot to its goal. It depends on the goals, not on who assigned them."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.control import ROUTE, Goals
from swarmops.contracts.grid import NONE, Cell
from swarmops.contracts.simulation import Simulator
from swarmops.routes import Routes

_BLOCKED: Final = -128
_FORWARD: Final = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])  # row and column of one cell ahead, by heading


class Guide:
    def __init__(self, simulator: Simulator) -> None:
        self._simulator, self._routes = simulator, Routes(simulator, turns=False)
        reach = np.arange(-simulator.rules.sensor_range, simulator.rules.sensor_range + 1)
        # What to add to the cell of a robot to get those that it sees.
        self._window = np.add.outer(reach * simulator.layout.stride, reach).ravel()
        self._envs = np.arange(simulator.batch.envs)[:, None, None]

    def write(self, goals: Goals, seen: NDArray[np.bool_], out: NDArray[np.int8]) -> None:
        """Write the `route` part of an observation: [E, A, len(ROUTE) + V * V].

        A robot without a goal gets zeros, and still learns which cells it cannot enter. The walls and the distances are
        those of the map, which everybody has. Where the shelves are now is something that a robot has to see: they only
        count in the cells of its window that are `seen`, [E, A, V, V], and not in those where its sensor has failed.
        """
        state, layout = self._simulator.state, self._simulator.layout
        cells, wanted = state.cells.astype(np.int64), goals.cell != NONE
        here, there = np.divmod(cells, layout.stride), np.divmod(goals.cell.astype(np.int64), layout.stride)
        offset = np.stack([there[0] - here[0], there[1] - here[1]], axis=-1)
        ahead, right = _FORWARD[state.headings], _FORWARD[(state.headings + 1) % 4]
        out[..., 0] = np.where(wanted, goals.task, 0)
        out[..., 1] = np.where(wanted, np.clip((offset * ahead).sum(axis=-1), -127, 127), 0)
        out[..., 2] = np.where(wanted, np.clip((offset * right).sum(axis=-1), -127, 127), 0)
        out[..., 3] = np.where(wanted, np.minimum(goals.remaining // 2, 127), 0)

        loaded, around = state.loads != NONE, cells[..., None] + self._window
        places = np.append(around, cells[..., None], axis=-1)
        left = self._routes.steps(goals.cell[..., None], loaded[..., None], places, np.zeros(1, np.int64))
        closer = np.clip(left[..., -1:].astype(np.int64) - left[..., :-1], -127, 127)
        blocked = (state.codes.reshape(len(cells), -1)[self._envs, around] & Cell.WALL) != 0
        shelf = self._resting()[self._envs, around] & seen.reshape(around.shape)
        blocked |= loaded[..., None] & shelf & (self._window != 0)
        out[..., len(ROUTE) :] = np.where(blocked, _BLOCKED, closer)

    def _resting(self) -> NDArray[np.bool_]:
        """[E, cells]: where there is a shelf on the floor. The code of a cell does not always tell: with robots that go
        through each other, one of them may carry its shelf over another shelf."""
        state = self._simulator.state
        envs, robots = np.nonzero(state.loads != NONE)
        rests = state.shelf_cells != NONE
        rests[envs, state.loads[envs, robots]] = False
        floor = np.zeros((len(rests), state.codes[0].size), np.bool_)
        envs, shelves = np.nonzero(rests)
        floor[envs, state.shelf_cells[envs, shelves]] = True
        return floor
