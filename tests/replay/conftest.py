"""Episodes to record. Robots with a little noise play them, so that they do not get stuck."""

import numpy as np
import pytest
import recording
from strategies import Game

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace, Players
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.replay import Author, Replay
from swarmops.contracts.simulation import Batch, Energy, Rules
from swarmops.replay.record import record

NOTHING = np.zeros((0, 1, 1), np.uint8)  # a game brings actions, and here the robots choose theirs


@pytest.fixture(scope="session")
def author() -> Author:
    """Who signs the episodes. Nobody asks the controller again, so it does not matter that the noise is not in it."""
    players = Players(
        simulator=Component(name="reference"),
        dispatcher=Component(name="nearest"),
        controller=Component(name="uncoordinated"),
    )
    return Author(players=players, level=4)


@pytest.fixture(scope="session")
def eventful() -> list[EpisodeTrace]:
    """Deliveries, faults, empty batteries and robots in the way of others, on two maps of different size and shape:
    neither rows and columns nor north and south can be exchanged without anybody noticing."""
    maps = [
        WarehouseMap.from_rows("wide", ("..........", ".XX.XX.XX.", ".XX.XX.XX.", "...#......", "C...GG...C")),
        WarehouseMap.from_rows("tall", ("G...C.", ".XX.X.", ".XX.X.", "......", ".XX.X.", ".XX#X.", "G.....")),
    ]
    rules = Rules(
        robots=4,
        open_orders=6,
        arrivals_per_step=0.2,
        episode_steps=150,
        energy=Energy(capacity=90),
        lift_steps=2,
        service_steps=2,
        fault_probability=0.01,
        fault_steps=5,
    )
    return recording.record(Game(rules, Batch(2, 4_000_000, 5, 8), maps, NOTHING))


@pytest.fixture(scope="session")
def replay(eventful: list[EpisodeTrace], author: Author) -> Replay:
    return record(eventful[1], author, 1)
