"""Put a warehouse of any simulator in any situation: a test does the same to all of them."""

import hashlib
import struct
from collections.abc import Callable
from itertools import islice
from typing import Any, Final

import staging

from swarmops.contracts.grid import NONE, Counter
from swarmops.contracts.simulation import Simulator

type Change = Callable[[dict[str, Any]], object]  # of a state as the reference writes it

_FRONT: Final = 64  # of a copy of the engine: the hash of all that follows, and that of the game
_ACCOUNTS: Final = ("episode", "clock", "drawn", "created", "delivered", "rejected")


def _rearrange_the_engine(simulator: Simulator, env: int, change: Change) -> None:
    copy = simulator.snapshot(env)
    state = _read(copy[_FRONT:], simulator.rules.robots)
    change(state)
    body = copy[32:_FRONT] + _written(state)
    simulator.restore(env, hashlib.sha256(body).digest() + body)


# By simulator: it takes the state out, lets the test change it and puts it back.
REARRANGE: Final[dict[str, Callable[[Simulator, int, Change], None]]] = {
    "ghost": staging.rearrange,
    "native": _rearrange_the_engine,
    "reference": staging.rearrange,
}


def _read(body: bytes, robots: int) -> dict[str, Any]:
    words = iter(struct.unpack(f"<{len(body) // 4}I", body))
    state: dict[str, Any] = dict(zip(_ACCOUNTS, words, strict=False))
    pending = next(words)
    everybody = list[dict[str, Any]]()
    for _ in range(robots):
        cell, heading, load, busy, energy = islice(words, 5)
        everybody.append(
            {
                "cell": list(divmod(cell, 2**16)),
                "heading": heading,
                "load": None if load == NONE else load,
                "busy": busy,
                "energy": energy,
                "totals": list(islice(words, len(Counter))),
            }
        )
    rest = list(words)
    shelves, born = rest[: len(rest) - pending], iter(rest[len(rest) - pending :])
    return state | {
        "robots": everybody,
        "shelves": [list(divmod(cell, 2**16)) for cell in shelves[::2]],
        "orders": [list(islice(born, many)) for many in shelves[1::2]],
    }


def _written(state: dict[str, Any]) -> bytes:
    """What does not fit in its bits goes in as the largest number that does: nothing is that large."""
    words = [state[name] for name in _ACCOUNTS]
    words.append(sum(map(len, state["orders"])))
    for robot in state["robots"]:
        load = NONE if robot["load"] is None else robot["load"]
        words += [_place(robot["cell"]), robot["heading"], load, robot["busy"], robot["energy"], *robot["totals"]]
    for cell, orders in zip(state["shelves"], state["orders"], strict=False):
        words += [_place(cell), len(orders)]
    words += [born for orders in state["orders"] for born in orders]
    return struct.pack(f"<{len(words)}I", *(word if 0 <= word < 2**32 else 2**32 - 1 for word in words))


def _place(cell: list[int]) -> int:
    row, column = (part if 0 <= part < 2**16 else 2**16 - 1 for part in cell)
    return row << 16 | column
