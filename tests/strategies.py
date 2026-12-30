"""Random warehouses and games for the property tests. Small and crowded on purpose: conflicts are what matters."""

from typing import NamedTuple

import numpy as np
from hypothesis import strategies as st
from numpy.typing import NDArray

from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Tie

words = st.integers(0, 2**64 - 1)
_MARKS = "...#XXGC"  # each cell takes one of them: writing one twice makes it twice as likely


@st.composite
def floors(draw: st.DrawFn, *, largest: int = 7, marks: str = _MARKS) -> WarehouseMap:
    """Any map that is a warehouse: it does not promise a way between two cells."""
    height, width = draw(st.integers(1, largest)), draw(st.integers(2, largest))
    drawing = list(draw(st.text(marks, min_size=height * width, max_size=height * width)))
    shelf, station = draw(st.lists(st.integers(0, len(drawing) - 1), min_size=2, max_size=2, unique=True))
    drawing[shelf], drawing[station] = "X", "G"
    return WarehouseMap.from_rows("random", ["".join(drawing[r * width : (r + 1) * width]) for r in range(height)])


def anywhere(floor: WarehouseMap, random: np.random.Generator) -> tuple[int, int]:
    """Row and column of some cell without a wall."""
    free: list[list[int]] = np.argwhere(floor.flags != Cell.WALL).tolist()
    row, column = free[random.integers(len(free))]
    return row, column


class Game(NamedTuple):
    rules: Rules
    batch: Batch
    maps: list[WarehouseMap]
    actions: NDArray[np.uint8]  # [T, E, A] up to the end of the episode


@st.composite
def games(draw: st.DrawFn, *, maps: int = 1, envs: int = 1, crowd: int = 12, marks: str = _MARKS) -> Game:
    """Every rule turned on now and then. Robots mostly try to advance: turning in place they never meet."""
    plans = draw(st.lists(floors(marks=marks), min_size=1, max_size=maps))
    robots = draw(st.integers(1, min(crowd, *(int((plan.flags != Cell.WALL).sum()) for plan in plans))))
    shelves = min(int((plan.flags == Cell.STORAGE).sum()) for plan in plans)
    closed = shelves > 1 and draw(st.booleans())
    reissue = shelves <= robots or draw(st.booleans())
    rules = Rules(
        robots=robots,
        open_orders=draw(st.integers(1, shelves - (1 if reissue else robots) if closed else 6)),
        arrivals_per_step=None if closed else draw(st.sampled_from([0.0, 0.3, 2.0])),
        reissue_lifted=reissue,
        episode_steps=draw(st.integers(1, 25)),
        sensor_range=draw(st.integers(1, 2)),
        following=draw(st.sampled_from([True, True, False])),
        tie=draw(st.sampled_from([Tie.RANDOM, Tie.INDEX])),
        energy=Energy(capacity=draw(st.sampled_from([0, 7, 60])), wait=draw(st.integers(0, 1))),
        lift_steps=draw(st.sampled_from([1, 1, 3])),
        service_steps=draw(st.sampled_from([0, 0, 2])),
        fault_probability=draw(st.sampled_from([0.0, 0.0, 0.1])),
        fault_steps=draw(st.integers(1, 3)),
        sensor_dropout=draw(st.sampled_from([0.0, 0.0, 0.2])),
    )
    batch = Batch(envs, draw(st.integers(0, 2**40)), draw(words), draw(words))
    noise = np.random.default_rng(draw(words))
    shape = (rules.episode_steps, envs, robots)
    actions = noise.choice(6, p=[0.05, 0.6, 0.1, 0.1, 0.13, 0.02], size=shape).astype(np.uint8)  # 5 is no action
    return Game(rules, batch, plans, actions)
