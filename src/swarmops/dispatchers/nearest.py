"""The simplest way to share the work out: one robot after another, each takes what it has nearest."""

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from swarmops import _core
from swarmops.contracts.config import Strict
from swarmops.contracts.control import Goals
from swarmops.contracts.grid import NONE, Cell, Task
from swarmops.contracts.simulation import Simulator
from swarmops.dispatchers import DISPATCHERS
from swarmops.routes import Routes

_NEVER: Final = 2**32 - 1  # `StateView.shelf_since` of a shelf that nobody has asked for


class _Batch:
    """What does not change while a simulator lives."""

    def __init__(self, simulator: Simulator) -> None:
        self.simulator, self.routes = simulator, Routes(simulator)
        first, envs = simulator.batch.first_env, range(simulator.batch.envs)
        self.numbers = np.array([first + env for env in envs], np.uint64)
        floors = [simulator.maps[(first + env) % len(simulator.maps)].flags for env in envs]
        self.stations = self._cells([np.argwhere(flags == Cell.STATION).tolist() for flags in floors])
        self.storage = self._cells([np.argwhere(flags == Cell.STORAGE).tolist() for flags in floors])

    def _cells(self, places: list[list[list[int]]]) -> NDArray[np.uint16]:
        """[E, most]: cells of each warehouse, with a tail of NONE in those that have fewer."""
        cells = np.full((len(places), max(map(len, places))), NONE, np.uint16)
        for row, mine in zip(cells, places, strict=True):
            row[: len(mine)] = [self.simulator.layout.cell(*place) for place in mine]
        return cells


@DISPATCHERS.add("nearest", Strict)
class Nearest:
    """The order in which the robots choose is drawn in every episode, so that no robot wins for its number.

    A robot with a shelf takes it to the nearest station if somebody has asked for it, and if not, to the nearest free
    storage cell. An empty one goes for the nearest order that nobody has yet; of two as near, for the oldest. Nobody is
    sent where it cannot arrive, and nobody is sent to charge: a robot that runs out of energy stays where it is.
    """

    def __init__(self, options: Strict) -> None:
        del options
        self._batch: _Batch | None = None

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        """It decides every step afresh: there is nothing to forget."""

    def state_dict(self) -> dict[str, NDArray[Any]]:
        return {}

    def load_state_dict(self, state: Mapping[str, NDArray[Any]]) -> None:
        """There is nothing to remember either."""

    def assign(self, simulator: Simulator, goals: Goals) -> None:
        if self._batch is None or self._batch.simulator is not simulator:
            self._batch = _Batch(simulator)
        batch, state, lift = self._batch, simulator.state, simulator.rules.lift_steps
        cells, headings = state.cells[..., None], state.headings[..., None]
        empty, loaded = np.zeros((1, 1, 1), np.bool_), np.ones((1, 1, 1), np.bool_)
        resting = (state.loads[..., None] != np.arange(len(state.shelf_cells[0]))).all(axis=1)  # [E, S]
        on_the_floor = np.where(resting, state.shelf_cells, NONE)  # nobody is sent for a shelf in the air
        # [E, A, shelves, places or stations] in actions, wide enough to add up: from NONE on there is no way.
        to_shelf = batch.routes.steps(on_the_floor[:, None], empty, cells, headings).astype(np.int64)
        to_place = batch.routes.steps(batch.storage[:, None], loaded, cells, headings).astype(np.int64)
        to_station = batch.routes.steps(batch.stations[:, None], loaded, cells, headings).astype(np.int64)
        shelves = np.where(state.shelf_cells == NONE, 0, state.shelf_cells)[..., None, None]
        onward = batch.routes.steps(batch.stations[:, None, :, None], loaded[..., None], shelves, np.arange(4))
        from_shelf = onward.min(axis=(2, 3)).astype(np.int64)  # to the nearest station, looking wherever is best

        goals.task[:], goals.cell[:], goals.shelf[:], goals.remaining[:] = Task.IDLE, NONE, NONE, 0
        marks = _core.marks(simulator.batch.seed, batch.numbers, state.episode.astype(np.uint64), state.cells.shape[1])
        for env, turns in enumerate(marks.argsort(axis=1).tolist()):
            loads, since = state.loads[env].tolist(), state.shelf_since[env]
            waiting = resting[env] & (since != _NEVER)
            free = ~np.isin(batch.storage[env], on_the_floor[env])
            for robot in turns:
                shelf = loads[robot]
                if shelf == NONE:
                    left = np.where(waiting, to_shelf[env, robot] + lift + from_shelf[env], NONE)
                    best = shelf = int(np.lexsort((since, to_shelf[env, robot], left >= NONE))[0])
                    task, cell, options = Task.FETCH, state.shelf_cells[env, best], waiting
                elif since[shelf] != _NEVER:
                    left = to_station[env, robot]
                    best = int(left.argmin())
                    task, cell, options = Task.DELIVER, batch.stations[env, best], None
                else:
                    left = np.where(free, to_place[env, robot] + lift, NONE)
                    best = int(left.argmin())
                    task, cell, options = Task.STOW, batch.storage[env, best], free
                if left[best] >= NONE:
                    continue
                if options is not None:  # the others can go to the same station, but not for the same shelf or place
                    options[best] = False
                goals.task[env, robot], goals.cell[env, robot] = task, cell
                goals.shelf[env, robot], goals.remaining[env, robot] = shelf, left[best]
