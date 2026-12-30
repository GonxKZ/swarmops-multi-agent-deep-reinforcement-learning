"""The planner `inheritance` with the wishes of somebody else."""

from typing import Any
from unittest.mock import patch

import numpy as np
from controllers.match import Match, build
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from staging import rearrange
from strategies import Game, games

from swarmops.action_rules import ACTION_RULES, inheritance
from swarmops.action_rules.gumbel import drawn
from swarmops.contracts.config import Component
from swarmops.contracts.control import ActionRule, Goals, Level
from swarmops.contracts.grid import CANCELLED, NONE, Action, Cell, Event, Heading, Task
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Rules, Simulator, StepArrays

NEVER = -np.inf
relaxed = settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow])


def rule(simulator: Simulator) -> ActionRule:
    rule = ACTION_RULES.build(Component(name="inheritance"))
    rule.reset(simulator)
    return rule


def by_distance(simulator: Simulator, goals: Goals) -> NDArray[np.float32]:
    """[E, A, 5]: minus the steps that are left to the goal after each action, counting that one."""
    state, layout, energy = simulator.state, simulator.layout, simulator.rules.energy
    turn, toggle = (energy.turn, energy.toggle) if energy.capacity else (0, 0)
    scores = np.full((*state.cells.shape, 5), NEVER, np.float32)
    for env, robot in np.ndindex(state.cells.shape):
        cell, heading, goal = int(state.cells[env, robot]), int(state.headings[env, robot]), int(goals.cell[env, robot])
        loaded, charge = bool(state.loads[env, robot] != NONE), int(state.energy[env, robot])
        number = (simulator.batch.first_env + env) % len(simulator.maps)
        ways = None if goal == NONE else simulator.distances(goal, loaded=loaded, map_index=number)
        ahead = cell + [-layout.stride, 1, layout.stride, -1][heading]
        there = int(state.codes[env].flat[ahead])
        places = {Action.WAIT: (cell, heading), Action.LEFT: (cell, heading + 3), Action.RIGHT: (cell, heading + 1)}
        if not there & Cell.WALL and not (loaded and there & (Cell.SHELF | Cell.LOADED) == Cell.SHELF):
            places[Action.FORWARD] = (ahead, heading)
        mine = scores[env, robot]
        for action, (after, way) in places.items():
            mine[action] = -1 if ways is None else -1 - int(ways[(*layout.position(after), way % 4)])
        if ways is None or cell == goal:
            mine[Action.WAIT] = 0
        if charge < turn or state.busy[env, robot] > 0:
            mine[Action.LEFT] = mine[Action.RIGHT] = NEVER
        lifts = goals.task[env, robot] in (Task.FETCH, Task.STOW) and cell == goal
        if lifts and state.busy[env, robot] == 0 and charge >= toggle:
            mine[Action.TOGGLE] = 1
    return scores


@relaxed
@given(game=games(maps=2, envs=2))
def test_with_the_distances_it_is_the_planner(game: Game) -> None:
    """Without the draw, which would change who wins between two actions that are as good."""

    def as_they_are(_: Simulator, scores: NDArray[np.float32]) -> NDArray[np.float64]:
        return scores.astype(np.float64)

    match = Match(build("inheritance"), game.rules, game.batch, game.maps)
    behind, actions = rule(match.simulator), np.zeros_like(match.actions)
    with patch.object(inheritance, "drawn", as_they_are):
        for _ in range(game.rules.episode_steps):
            planned = match.decide()
            behind.choose(match.simulator, by_distance(match.simulator, match.goals), actions)
            np.testing.assert_array_equal(actions, planned)
            match.simulator.step(planned, match.step)


def wishes(step: StepArrays, random: np.random.Generator) -> NDArray[np.float32]:
    """[E, A, 5]: a policy that changes its mind in every step, and only wants what may be of some use."""
    assert step.allowed is not None
    allowed = (step.allowed[..., None] >> np.arange(5)) & 1 == 1
    logits = np.where(allowed, random.normal(0, 2, allowed.shape), NEVER)
    return (logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)).astype(np.float32)


@relaxed
@given(game=games(maps=2, envs=2), seed=st.integers(0, 2**32))
def test_nobody_crashes_whatever_they_want(game: Game, seed: int) -> None:
    match, random = Match(build("inheritance"), game.rules, game.batch, game.maps), np.random.default_rng(seed)
    behind = rule(match.simulator)
    for _ in range(game.rules.episode_steps):
        behind.choose(match.simulator, wishes(match.step, random), match.actions)
        match.simulator.step(match.actions, match.step)
        broken = (match.events & Event.FAULT).any(axis=1)  # drawn when the actions are already known
        assert not (match.events[~broken] & (CANCELLED | Event.DEPLETED | Event.INVALID)).any()


@relaxed
@given(game=games(maps=2, envs=2, crowd=3), seed=st.integers(0, 2**32))
def test_with_nobody_near_it_does_what_the_policy_draws(game: Game, seed: int) -> None:
    match, random = Match(build("inheritance"), game.rules, game.batch, game.maps), np.random.default_rng(seed)
    behind, state = rule(match.simulator), match.simulator.state
    for _ in range(game.rules.episode_steps):
        scores = wishes(match.step, random)
        behind.choose(match.simulator, scores, match.actions)
        rows, columns = np.divmod(state.cells.astype(np.int64), match.simulator.layout.stride)
        apart = np.abs(rows[..., None] - rows[:, None]) + np.abs(columns[..., None] - columns[:, None])
        alone = (apart > 2).sum(axis=-1) == game.rules.robots - 1  # no two robots can want the same cell
        chosen = drawn(match.simulator, scores).argmax(axis=-1)
        np.testing.assert_array_equal(match.actions[alone], chosen[alone])
        match.simulator.step(match.actions, match.step)


def test_it_turns_round_between_the_shelves() -> None:
    """A loaded robot cannot enter the places at its sides, and it still turns towards them."""
    floor = WarehouseMap.from_rows("aisle", ["X.X", "X.X", "X.X", ".G."])
    match = Match(build("inheritance"), Rules(robots=1, open_orders=1, episode_steps=4), Batch(), [floor])

    def load(state: dict[str, Any]) -> None:
        state["shelves"][0] = [1, 1]
        state["robots"][0] |= {"cell": [1, 1], "heading": Heading.NORTH, "load": 0}

    rearrange(match.simulator, 0, load)
    behind, turns = rule(match.simulator), np.full((1, 1, 5), -1000, np.float32)
    turns[..., Action.LEFT] = 0
    headings: list[int] = []
    for _ in range(4):
        behind.choose(match.simulator, turns, match.actions)
        match.simulator.step(match.actions, match.step)
        headings.append(int(match.simulator.state.headings[0, 0]))
    assert headings == [Heading.WEST, Heading.SOUTH, Heading.EAST, Heading.NORTH]


def test_it_looks_at_everybody() -> None:
    """So the policy that uses it is no longer decentralised, and the results have to say so."""
    assert ACTION_RULES.build(Component(name="inheritance")).level == Level.GLOBAL
