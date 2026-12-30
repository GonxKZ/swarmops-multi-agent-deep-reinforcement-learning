"""What happens between Python and the engine: whose memory it is, and what a wrong argument says."""

import gc
import threading
from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from swarmops import _core, _engine
from swarmops.contracts.config import Component
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays
from swarmops.simulators import SIMULATORS
from swarmops.simulators.warehouse import RULES_VERSION


def warehouses(floor: WarehouseMap, envs: int = 2, episode_steps: int = 500) -> Simulator:
    rules = Rules(robots=3, open_orders=2, episode_steps=episode_steps)
    simulator = SIMULATORS.build(Component(name="native"))(rules, Batch(envs=envs), [floor])
    simulator.reset(StepArrays())
    return simulator


def test_both_simulators_play_by_the_same_rules() -> None:
    assert _engine.RULES_VERSION == RULES_VERSION


def test_the_arrays_outlive_the_simulator(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator = warehouses(drawn_maps["open"])
    codes, copy = simulator.state.codes, simulator.state.codes.copy()
    del simulator
    gc.collect()
    others = [warehouses(drawn_maps["open"]) for _ in range(20)]  # somebody who would take that memory
    np.testing.assert_array_equal(codes, copy)
    assert len(others) == 20


def test_nobody_can_make_them_writeable(drawn_maps: dict[str, WarehouseMap]) -> None:
    with pytest.raises(ValueError, match="WRITEABLE"):
        warehouses(drawn_maps["open"]).state.cells.setflags(write=True)


def test_the_arrays_follow_the_game(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator = warehouses(drawn_maps["open"])
    clock = simulator.state.step
    simulator.step(np.zeros((2, 3), np.uint8), StepArrays())
    assert clock.tolist() == [1, 1]


@pytest.mark.parametrize(
    ("wrong", "error", "message"),
    [
        (np.zeros((2, 3), np.int64), TypeError, "actions: it takes an array of uint8, and this one is of int64"),
        (np.zeros((2, 3), ">u2"), TypeError, "actions: it takes an array of uint8, and this one is of >u2"),
        (np.zeros((3, 2), np.uint8), ValueError, r"actions: .* shape \(2, 3\), and this one has \(3, 2\)"),
        (np.zeros(6, np.uint8), ValueError, r"actions: .* shape \(2, 3\), and this one has \(6,\)"),
        (np.zeros((4, 3), np.uint8)[::2], ValueError, "actions: it takes a contiguous"),
        ([[0, 0, 0], [0, 0, 0]], TypeError, "incompatible function arguments"),  # nor a list: nothing is converted
    ],
)
def test_a_wrong_array_says_what_is_wrong(
    drawn_maps: dict[str, WarehouseMap], wrong: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        warehouses(drawn_maps["open"]).step(wrong, StepArrays())


def test_an_array_that_starts_between_two_numbers(drawn_maps: dict[str, WarehouseMap]) -> None:
    """NumPy makes them when it reads a file in place. The engine would read each number in two halves."""
    apart = np.zeros(2 * 3 * 4 + 1, np.uint8)[1:].view(np.uint32).reshape(2, 3)
    assert not apart.flags.aligned
    with pytest.raises(ValueError, match="events"):
        warehouses(drawn_maps["open"]).step(np.zeros((2, 3), np.uint8), StepArrays(events=apart))


def test_a_second_thread_is_an_error(drawn_maps: dict[str, WarehouseMap]) -> None:
    """Python lets the other threads run during a step. One that comes in finds the door closed, and changes nothing."""
    simulator = warehouses(drawn_maps["open"], envs=512, episode_steps=100_000)
    actions, over = np.ones((512, 3), np.uint8), threading.Event()
    refused, played = list[str](), 0

    def look() -> None:
        while not over.is_set():
            try:
                simulator.digest(0)
            except RuntimeError as error:
                refused.append(str(error))

    other = threading.Thread(target=look)
    other.start()
    try:
        for _ in range(20_000):
            try:
                simulator.step(actions, StepArrays())
                played += 1
            except RuntimeError as error:
                refused.append(str(error))
            if len(refused) > 10 and played > 10:
                break
    finally:
        over.set()
        other.join()
    assert set(refused) == {"another thread is using these warehouses"}
    assert (simulator.state.step == played).all()


QUESTIONS: Final[dict[str, Callable[[Simulator], object]]] = {
    "restore": lambda simulator: simulator.restore(9, simulator.snapshot(0)),
    "restart": lambda simulator: simulator.restart(9, 0),
    "a map": lambda simulator: simulator.distances(simulator.layout.cell(0, 0), loaded=False, map_index=9),
    "distances now": lambda simulator: simulator.distances(simulator.layout.cell(0, 0), loaded=False, env=9),
    "orders": lambda simulator: simulator.orders(9),
    "digest": lambda simulator: simulator.digest(9),
    "snapshot": lambda simulator: simulator.snapshot(9),
}


@pytest.mark.parametrize("question", QUESTIONS)
def test_there_is_no_warehouse_nine(drawn_maps: dict[str, WarehouseMap], question: str) -> None:
    with pytest.raises(IndexError, match=r"there is no (warehouse|map) 9"):
        QUESTIONS[question](warehouses(drawn_maps["open"]))


def test_there_is_no_episode_after_the_last_one(drawn_maps: dict[str, WarehouseMap]) -> None:
    simulator = warehouses(drawn_maps["open"])
    simulator.restart(0, 2**32 - 1)
    with pytest.raises(ValueError, match="no episode after"):
        simulator.reset(StepArrays())
    assert simulator.state.episode.tolist() == [2**32 - 1, 0]  # and the other one has not gone on either


def test_it_says_how_it_was_built() -> None:
    assert "-ffp-contract=off" in _engine.compiler()
    assert _engine.compiler() == _core.compiler()
