"""Put a warehouse of the reference in any situation, through the copies that it takes back."""

import hashlib
import json
from collections.abc import Callable
from typing import Any

import numpy as np

from swarmops.contracts.simulation import Simulator, StepArrays


def rearrange(simulator: Simulator, env: int, change: Callable[[dict[str, Any]], object]) -> None:
    """`change` edits the state as `snapshot` writes it. The simulator refuses one that does not add up: whoever moves
    the clock or the energy of a robot has to change its totals too."""
    copy = json.loads(simulator.snapshot(env)[32:])
    change(copy["state"])
    body = json.dumps(copy).encode()
    simulator.restore(env, hashlib.sha256(body).digest() + body)


def look(simulator: Simulator, out: StepArrays) -> None:
    """Write what the robots see now, without starting any episode."""
    simulator.reset(out, np.zeros(simulator.batch.envs, np.bool_))
