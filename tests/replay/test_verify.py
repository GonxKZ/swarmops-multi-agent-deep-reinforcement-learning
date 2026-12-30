"""Playing an episode again: what the file says has to be what the simulator does."""

from collections.abc import Mapping
from itertools import accumulate
from typing import Any

import pytest
import recording
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from strategies import Game, games

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace, Players
from swarmops.contracts.grid import Action, Event
from swarmops.contracts.replay import Author, Replay, Series
from swarmops.replay.record import record
from swarmops.replay.verify import verify

relaxed = settings(deadline=None, max_examples=30, suppress_health_check=[HealthCheck.too_slow])
OBEYED = Event.MOVED | Event.TURNED


def changed(replay: Replay, part: str, **values: Any) -> Replay:
    """The same file with something else written in one of its parts."""
    return replay.model_copy(update={part: getattr(replay, part).model_copy(update=values)})


def add(series: Series, robot: int, step: int, much: int) -> Series:
    """One value of a column changed, and the ones after it left as they were."""
    rows = [list(row) for row in series]
    rows[robot][step] += much
    if step + 1 < len(rows[robot]):
        rows[robot][step + 1] -= much
    return tuple(map(tuple, rows))


@relaxed
@given(game=games(maps=3, envs=3))
def test_an_episode_comes_out_the_same_again(game: Game, author: Author) -> None:
    for trace in recording.record(game):
        assert verify(record(trace, author, 1)) is None


def test_a_later_episode_is_played_with_its_own_number(eventful: list[EpisodeTrace], author: Author) -> None:
    replay = record(eventful[0], author, 1)
    another = verify(changed(replay, "recipe", episode=1))
    assert another is not None
    assert another.step == 0


@given(data=st.data())
@relaxed
def test_a_changed_action_is_found_in_the_step_where_it_was_changed(replay: Replay, data: st.DataObject) -> None:
    """Even if the rest of the file is left alone, as when somebody touches it by hand."""
    robot = data.draw(st.integers(0, replay.robots - 1))
    obeyed = [step for step, events in enumerate(accumulate(replay.columns.events[robot])) if events & OBEYED]
    step = data.draw(st.sampled_from(obeyed))
    row = replay.recipe.actions[robot]
    other = str(int(Action.RIGHT if int(row[step]) == Action.LEFT else Action.LEFT))
    actions = list(replay.recipe.actions)
    actions[robot] = row[:step] + other + row[step + 1 :]
    difference = verify(changed(replay, "recipe", actions=tuple(actions)))
    assert difference is not None
    assert difference.step == step + 1  # what the action does is seen in the next state


def test_the_digests_find_it_too_when_the_columns_agree_with_the_change(
    eventful: list[EpisodeTrace], author: Author
) -> None:
    """The other way of spoiling a file: another episode, all of it in its place, with the digests of this one."""
    replay = record(eventful[1], author, 1)
    digests = list(replay.recipe.digests)
    digests[2] = (100, "0123456789abcdef")
    difference = verify(changed(replay, "recipe", digests=tuple(digests)))
    assert difference is not None
    assert difference.step == 100
    assert "digest" in difference.what
    assert "0123456789abcdef" in difference.what


@pytest.mark.parametrize("name", ["cell", "heading", "load", "energy", "events"])
def test_a_column_that_does_not_say_what_happened_is_found(replay: Replay, name: str) -> None:
    """The viewer shows the columns, so a file whose actions are right could still tell another story."""
    column = add(getattr(replay.columns, name), 2, 77, 1)
    difference = verify(changed(replay, "columns", **{name: column}))
    assert difference is not None
    assert difference.step == (78 if name == "events" else 77)
    assert "robot 2" in difference.what
    assert name in difference.what


def test_events_are_told_by_their_names(replay: Replay) -> None:
    """They are bits of a number, and nobody reads bits."""
    step = list(accumulate(replay.columns.events[0])).index(Event.MOVED)
    column = add(replay.columns.events, 0, step, -Event.MOVED)
    difference = verify(changed(replay, "columns", events=column))
    assert difference == (step + 1, "robot 0: events is MOVED, and the file says none")


def test_orders_that_were_not_like_that_are_found(replay: Replay) -> None:
    (shelf, born, done, robot), *others = replay.orders
    assert done > born
    moved = ((shelf, born + 1, done, robot), *others)
    difference = verify(replay.model_copy(update={"orders": moved}))
    assert difference is not None
    assert "order" in difference.what


def test_other_rules_are_refused_and_told_why(replay: Replay) -> None:
    with pytest.raises(ValueError, match=r"version 2.*version 1"):
        verify(changed(replay, "recipe", rules_version=2))


def player(name: str, options: Mapping[str, Any] | None = None) -> Component:
    return Component(name=name, options=dict(options or {}))


@pytest.mark.parametrize(
    ("simulator", "message"),
    [(player("another"), "'another' is not one of"), (player("reference", {"speed": 2}), "speed")],
)
def test_a_simulator_that_is_not_here_is_refused(replay: Replay, simulator: Component, message: str) -> None:
    players = replay.author.players
    other = Players(simulator=simulator, dispatcher=players.dispatcher, controller=players.controller)
    with pytest.raises(ValueError, match=message):
        verify(changed(replay, "author", players=other))


def test_an_episode_of_robots_that_go_through_each_other_is_played_with_their_simulator(
    eventful: list[EpisodeTrace], author: Author
) -> None:
    """The bound without collisions is another simulator: the file says which, and `reference` does something else."""
    ghosts = Players(
        simulator=player("ghost"), dispatcher=author.players.dispatcher, controller=author.players.controller
    )
    replay = record(eventful[1], author, 1)
    assert verify(replay) is None
    assert verify(changed(replay, "author", players=ghosts)) is not None
