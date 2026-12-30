"""The file of an episode: what it says, how much it takes, and what happens with one that somebody has spoilt."""

import gzip
import json
import tracemalloc
import zlib
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

import numpy as np
import pytest
import recording
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace
from swarmops.contracts.grid import NONE
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.replay import Author, Replay, Series
from swarmops.contracts.simulation import Batch, Rules
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play
from swarmops.replay import files
from swarmops.replay.files import LARGEST, pack, read, unpack, write
from swarmops.replay.record import record
from swarmops.simulators import SIMULATORS

relaxed = settings(deadline=None, max_examples=30, suppress_health_check=[HealthCheck.too_slow])


def told(series: Series) -> list[list[int]]:
    """[robot][step]: the values that a column stands for."""
    return [list(accumulate(row)) for row in series]


# --- what it says -----------------------------------------------------------------------------------------------------


def test_it_says_all_that_happened(eventful: list[EpisodeTrace], author: Author) -> None:
    for trace, (height, width) in zip(eventful, [(5, 10), (7, 6)], strict=True):
        replay = unpack(pack(record(trace, author, 1)))
        assert (replay.robots, replay.steps) == (4, 150)
        assert len(replay.floor.rows) == height
        columns = replay.columns
        for robot in range(4):
            cells = [divmod(cell, width) for cell in told(columns.cell)[robot]]
            assert cells == [trace.layout.position(cell) for cell in trace.cells[:, robot].tolist()]
            goals = [None if goal == -1 else divmod(goal, width) for goal in told(columns.goal)[robot]]
            assert goals == [
                None if goal == NONE else trace.layout.position(goal) for goal in trace.goals[:, robot].tolist()
            ]
            loads = [NONE if load == -1 else load for load in told(columns.load)[robot]]
            assert loads == trace.loads[:, robot].tolist()
            assert told(columns.heading)[robot] == trace.headings[:, robot].tolist()
            assert told(columns.events)[robot] == trace.events[:, robot].tolist()
            assert told(columns.energy)[robot] == trace.energy[:, robot].tolist()
            assert list(map(int, replay.recipe.actions[robot])) == trace.actions[:, robot].tolist()
        assert [list(order) for order in replay.orders] == trace.orders.tolist()
        assert [(step, int(digest, 16)) for step, digest in replay.recipe.digests] == list(trace.digests)
        assert {len(digest) for _, digest in replay.recipe.digests} == {16}


def test_it_says_how_to_play_it_again(eventful: list[EpisodeTrace], author: Author) -> None:
    replay = record(eventful[1], author, 7)
    assert replay.author == author
    assert replay.recipe.rules_version == 7
    assert replay.recipe.rules == eventful[1].rules
    assert (replay.recipe.seed, replay.recipe.demand_seed) == (5, 8)
    assert (replay.recipe.env, replay.recipe.episode) == (4_000_001, 0)
    assert WarehouseMap.from_rows("tall", replay.floor.rows).fingerprint == replay.floor.sha256
    assert replay.recipe.commit
    assert replay.recipe.package


@relaxed
@given(game=games(maps=3, envs=2))
def test_what_is_written_is_what_is_read(game: Game, author: Author) -> None:
    for trace in recording.record(game):
        replay = record(trace, author, 1)
        assert unpack(pack(replay)) == replay


def test_an_action_that_does_not_exist_takes_one_digit_too(eventful: list[EpisodeTrace], author: Author) -> None:
    """The simulator does the same with all of them, so they are all written as a 9."""
    actions = eventful[0].actions.copy()
    actions[:3, 0] = 5, 9, 200
    assert record(replace(eventful[0], actions=actions), author, 1).recipe.actions[0][:3] == "599"


def test_the_same_episode_gives_the_same_bytes(replay: Replay, tmp_path: Path) -> None:
    write(replay, tmp_path / "one.swarm.json.gz")
    write(replay, tmp_path / "two.swarm.json.gz")
    assert (tmp_path / "one.swarm.json.gz").read_bytes() == (tmp_path / "two.swarm.json.gz").read_bytes()
    assert read(tmp_path / "one.swarm.json.gz") == replay


@pytest.mark.parametrize("size", ["small", "large"])
def test_sixteen_robots_and_five_hundred_steps_take_less_than_twenty_kilobytes(
    size: str, rware_maps: dict[str, WarehouseMap], author: Author
) -> None:
    """Robots that go through each other never stop, and those that stand still would take nothing."""
    game = Game(Rules(robots=16, open_orders=16), Batch(), [rware_maps[size]], np.zeros((0, 1, 1), np.uint8))
    simulator, suite = recording.open_game(game)
    ghost = SIMULATORS.build(Component(name="ghost"))(suite.rules, simulator.batch, simulator.maps)
    dispatcher = DISPATCHERS.build(Component(name="nearest"))
    (trace,) = play(ghost, dispatcher, CONTROLLERS.build(Component(name="uncoordinated")), suite)
    assert (np.diff(trace.cells.astype(np.int64), axis=0) != 0).mean() > 0.6
    assert len(pack(record(trace, author, 1))) < 20_000


# --- what is wrong with it --------------------------------------------------------------------------------------------


@given(data=st.data())
@relaxed
def test_a_file_cut_short_is_refused_with_a_message(replay: Replay, data: st.DataObject) -> None:
    whole = pack(replay)
    cut = data.draw(st.integers(0, len(whole) - 1))
    with pytest.raises(ValueError, match=r"cut short|empty|not an episode"):
        unpack(whole[:cut])


@given(data=st.data())
@relaxed
def test_a_damaged_file_is_refused_with_a_message_or_says_the_same(replay: Replay, data: st.DataObject) -> None:
    spoilt = bytearray(pack(replay))
    spoilt[data.draw(st.integers(0, len(spoilt) - 1))] ^= data.draw(st.integers(1, 255))
    try:
        found = unpack(bytes(spoilt))
    except ValueError:
        return  # `main` shows its message
    assert found == replay  # some bytes of the header say nothing, such as the system


def test_something_after_the_end_is_refused(replay: Replay) -> None:
    whole = pack(replay)
    for more in (b"\0", whole):
        with pytest.raises(ValueError, match="after the end"):
            unpack(whole + more)


def test_a_file_that_would_fill_the_memory_is_refused_before_it_does() -> None:
    """Ten gigabytes of blanks that take some ten megabytes."""
    squeeze = zlib.compressobj(9, wbits=31)

    def megabyte() -> bytes:
        return squeeze.compress(b" " * 2**20) + squeeze.flush(zlib.Z_FULL_FLUSH)  # it leans on nothing before it

    bomb = megabyte() + megabyte() * 10_000
    assert len(bomb) < 2**24
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="32 MB"):
            unpack(bomb)
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert most < 4 * LARGEST


def test_a_file_without_compressing_is_read_too(replay: Replay) -> None:
    """Some servers and some mail programs take the compression away."""
    assert unpack(gzip.decompress(pack(replay))) == replay
    with pytest.raises(ValueError, match="32 MB"):
        unpack(b" " * (LARGEST + 1))


def test_an_episode_that_could_not_be_read_again_is_not_written(
    replay: Replay, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lost = replay.model_copy(update={"steps": replay.steps + 1})
    with pytest.raises(ValueError, match="151 steps"):
        write(lost, tmp_path / "lost.swarm.json.gz")
    monkeypatch.setattr(files, "LARGEST", 1000)
    with pytest.raises(ValueError, match="32 MB"):
        write(replay, tmp_path / "endless.swarm.json.gz")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("hello", "not an episode"),
        ("[1, 2]", "not an episode"),
        ("{}", "not an episode"),
        ("[" * 200_000, "not an episode"),
        ('{"format": "swarmops-replay"}', "not an episode"),
        ('{"format": "another", "version": 1}', "'another'"),
        ('{"format": "swarmops-replay", "version": 2}', "version 2.*version 1"),
        ('{"format": "swarmops-replay", "version": "1"}', "not an episode"),
    ],
)
def test_something_else_is_refused_and_told_why(text: str, message: str) -> None:
    for data in (text.encode(), gzip.compress(text.encode())):
        with pytest.raises(ValueError, match=message):
            unpack(data)


def test_what_a_file_does_not_say_is_an_error(replay: Replay) -> None:
    """Even if it has a default: that of another version of the program would make it another episode."""
    said = json.loads(gzip.decompress(pack(replay)))
    del said["recipe"]["rules"]["energy"]["wait"]
    with pytest.raises(ValueError, match=r"recipe\.rules\.energy\.wait"):
        unpack(json.dumps(said).encode())


def test_a_file_that_is_not_there_is_a_message(tmp_path: Path, replay: Replay) -> None:
    with pytest.raises(ValueError, match="nowhere"):
        read(tmp_path / "nowhere.swarm.json.gz")
    with pytest.raises(ValueError, match="directory"):
        read(tmp_path)
    with pytest.raises(ValueError, match="nowhere"):
        write(replay, tmp_path / "nowhere" / "one.swarm.json.gz")
