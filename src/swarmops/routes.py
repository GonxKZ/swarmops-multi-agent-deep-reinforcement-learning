"""How far the robots are from their goals, for whoever has to ask about many of them in every step."""

import numpy as np
from numpy.typing import NDArray

from swarmops import _core
from swarmops.contracts.grid import NONE
from swarmops.contracts.simulation import Simulator


class Routes:
    """The distances of `Simulator.distances`, each table worked out the first time that a robot needs it.

    A loaded robot goes around every storage cell, as if all of them had their shelf.
    """

    def __init__(self, simulator: Simulator, *, turns: bool = True) -> None:
        self._layout, self._maps, self._turns = simulator.layout, simulator.maps, turns
        first, maps = simulator.batch.first_env, len(simulator.maps)
        self._map = np.array([(first + env) % maps for env in range(simulator.batch.envs)])  # that each warehouse plays
        self._box = (self._layout.height + 2 * self._layout.border, self._layout.stride)
        cells = self._box[0] * self._box[1]
        # Which table leads to each goal, by map and by load; -1 while nobody has asked. The first one leads nowhere: it
        # is that of a robot without a goal, and stands for cell 0, a corner of the border where no goal can be.
        self._rows = np.full((maps, 2, cells), -1)
        self._rows[..., 0] = 0
        self._tables = np.full((1, cells, 4), NONE, np.uint16)

    def steps(
        self,
        goals: NDArray[np.uint16],
        loaded: NDArray[np.bool_],
        cells: NDArray[np.integer],
        headings: NDArray[np.integer],
    ) -> NDArray[np.uint16]:
        """Actions left, or cells without `turns`, from each place to each goal; NONE without a way or without a goal.

        The arrays are broadcast together, and their first axis is that of the warehouses.
        """
        maps = self._map.reshape(-1, *[1] * (goals.ndim - 1))
        asked = np.broadcast_arrays(maps, loaded.astype(np.int64), np.where(goals == NONE, 0, goals))
        rows = self._rows[tuple(asked)]
        if (rows < 0).any():
            self._add(np.unique(np.stack(asked, axis=-1)[rows < 0], axis=0).tolist())
            rows = self._rows[tuple(asked)]
        return self._tables[rows, cells, headings]

    def _add(self, missing: list[list[int]]) -> None:
        fresh, border = np.full((len(missing), *self._box, 4), NONE, np.uint16), self._layout.border
        for k, (index, loaded, goal) in enumerate(missing):
            flags = self._maps[index].flags
            steps = _core.distances(flags, self._layout.position(goal), loaded=bool(loaded), turns=self._turns)
            fresh[k, border:, border:][: flags.shape[0], : flags.shape[1]] = steps
        for k, key in enumerate(missing):
            self._rows[*key] = len(self._tables) + k
        self._tables = np.concatenate([self._tables, fresh.reshape(len(missing), -1, 4)])
