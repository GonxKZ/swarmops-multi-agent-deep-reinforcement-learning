"""How a policy draws its actions. Every rule that samples shares these numbers, so that two rules can be compared."""

import numpy as np
from numpy.typing import NDArray

from swarmops import _core
from swarmops.contracts.grid import Use
from swarmops.contracts.simulation import Simulator


def drawn(simulator: Simulator, scores: NDArray[np.float32]) -> NDArray[np.float64]:
    """[E, A, 5]: the scores, which are logarithms of probabilities, with noise added.

    The best action of a robot is then a draw from its probabilities. The next one is what it would draw if the best did
    not exist, and so on: the Gumbel-max trick. An action with a score of minus infinity keeps it.

    The noise depends on the seed, the warehouse, the episode and the step, and not on the batch.
    """
    batch, state = simulator.batch, simulator.state
    envs, robots, actions = scores.shape
    numbers = np.uint64(batch.first_env) + np.arange(envs, dtype=np.uint64)
    moment = (numbers, state.episode.astype(np.uint64), state.step.astype(np.uint64))
    bits = _core.draw(batch.seed, *moment, Use.POLICY, robots * actions)
    uniform = ((bits >> np.uint64(12)) + 0.5) * 2.0**-52  # with 52 bits it is never 0 nor 1, which have no logarithm
    return scores.astype(np.float64) - np.log(-np.log(uniform)).reshape(scores.shape)
