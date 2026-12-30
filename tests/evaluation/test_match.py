"""A suite, from its scenarios to its rows."""

from collections.abc import Mapping

import pytest
from evaluation.tables import without_times
from recording import Restless

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import Players, Suite
from swarmops.evaluation.match import Match
from swarmops.maps.catalogue import load_suite

PLAYERS = Players(
    simulator=Component(name="reference"),
    dispatcher=Component(name="nearest"),
    controller=Component(name="uncoordinated"),
)


class Counting(Restless):
    """Its notes take the name of something that is measured already."""

    def notes(self, env: int) -> Mapping[str, int]:
        return {"deliveries": 1000, "nodes": 3}


class Silent(Restless):
    """Without notes: those of the other one say which place of the batch it is playing in."""

    def notes(self, env: int) -> Mapping[str, int]:
        return {}


def test_neither_the_threads_nor_the_batch_change_a_row(suite: Suite) -> None:
    whole = Match(suite, PLAYERS, Silent()).play()
    assert [row.scenario.env for row in whole] == [100, 101, 102, 103, 104, 105]
    assert [row.scenario.map for row in whole] == ["long", "wide"] * 3
    assert len({row.metrics["cells_moved"] for row in whole}) > 1
    for batch, threads in ((1, 1), (1, 4), (4, 1), (6, 4), (100, 2)):
        rows = Match(suite, PLAYERS, Silent(), batch=batch, threads=threads).play()
        assert without_times(rows) == whole


def test_a_match_can_be_played_again(suite: Suite) -> None:
    """The validation of a training run does it all the time, and nothing is left from the time before."""
    match = Match(suite, PLAYERS, Restless(), batch=4)
    assert match.play() == match.play()


def test_there_are_times_when_a_single_warehouse_plays_with_a_single_thread(suite: Suite) -> None:
    times = {"decision_ms_median", "decision_ms_p99", "decision_ms_max"}
    for batch, threads, expected in ((1, 1, times), (1, 2, set[str]()), (2, 1, set[str]()), (None, 1, set[str]())):
        for row in Match(suite, PLAYERS, Restless(), batch=batch, threads=threads).play():
            assert {name for name in row.metrics if name.startswith("decision")} == expected


def test_a_row_has_what_every_metric_measures(suite: Suite) -> None:
    keys = {name for row in Match(suite, PLAYERS, Restless()).play() for name in row.metrics}
    assert {"deliveries", "mean_return", "cells_moved", "cancelled", "jain_distance", "density", "warehouse"} <= keys


def test_a_row_says_who_played_and_with_which_rules(suite: Suite, trained: Component) -> None:
    """With all the options of each one, and without the folders of this computer."""
    match = Match(suite, PLAYERS.model_copy(update={"controller": trained}))
    assert match.players.controller == Component(name="trained", options={"rule": "sample"})
    assert match.weights
    assert match.rules_version >= 1
    for row in match.play():
        assert (row.players, row.weights) == (match.players, match.weights)
        assert row.rules_fingerprint == suite.rules.fingerprint()


def test_a_policy_in_training_plays_from_memory(suite: Suite) -> None:
    """There is no file yet to build it from: what the rows say of it is what they are told."""
    policy = Component(name="policy", options={"decisions": 1000})
    match = Match(suite, PLAYERS.model_copy(update={"controller": policy}), Restless())
    assert all(row.players.controller == policy for row in match.play())


def test_two_things_cannot_have_the_same_name(suite: Suite) -> None:
    with pytest.raises(ValueError, match=r"deliveries.*twice"):
        Match(suite, PLAYERS, Counting()).play()


@pytest.mark.parametrize(("batch", "threads"), [(0, 1), (-1, 1), (1, 0)])
def test_somebody_has_to_play(suite: Suite, batch: int, threads: int) -> None:
    with pytest.raises(ValueError, match="at least one"):
        Match(suite, PLAYERS, Restless(), batch=batch, threads=threads)


@pytest.mark.parametrize("role", ["simulator", "dispatcher", "controller"])
def test_the_players_have_to_exist(suite: Suite, role: str) -> None:
    with pytest.raises(ValueError, match="'nobody' is not one of"):
        Match(suite, PLAYERS.model_copy(update={role: Component(name="nobody")}))
    odd = Component(name=getattr(PLAYERS, role).name, options={"speed": 2})
    with pytest.raises(ValueError, match="speed"):
        Match(suite, PLAYERS.model_copy(update={role: odd}))


@pytest.mark.usefixtures("suite")
def test_a_test_suite_is_opened_on_purpose() -> None:
    with pytest.raises(ValueError, match="final"):
        Match(load_suite("kept"), PLAYERS)
    assert len(Match(load_suite("kept"), PLAYERS, final=True).play()) == 6
