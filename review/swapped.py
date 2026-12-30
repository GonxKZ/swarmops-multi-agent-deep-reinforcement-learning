"""Stand-in for another default: as `nearest`, but the robots without a shelf swap what they go for."""

import numpy as np

from swarmops.contracts.config import Strict
from swarmops.contracts.control import Goals
from swarmops.contracts.grid import Task
from swarmops.contracts.simulation import Simulator
from swarmops.dispatchers import DISPATCHERS
from swarmops.dispatchers.nearest import Nearest


@DISPATCHERS.add("swapped", Strict)
class Swapped(Nearest):
    def assign(self, simulator: Simulator, goals: Goals) -> None:
        super().assign(simulator, goals)
        for env in range(len(goals.task)):
            going = np.flatnonzero(goals.task[env] == Task.FETCH)
            for array in (goals.cell, goals.shelf, goals.remaining):
                array[env, going] = array[env, going[::-1]]
