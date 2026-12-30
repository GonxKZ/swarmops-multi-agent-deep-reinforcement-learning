"""What every registered simulator has to do. A new one is tested by being there."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from pydantic import JsonValue
from recording import Restless
from strategies import Game, games

from swarmops import _core
from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import CANCELLED, HEADING_SHIFT, NONE, Action, Cell, Counter, Event, Heading, Use
from swarmops.contracts.maps import WarehouseMap
from swarmops.contracts.simulation import Batch, Energy, Rules, Simulator, StepArrays, Tie
from swarmops.controllers import CONTROLLERS
from swarmops.dispatchers import DISPATCHERS
from swarmops.evaluation.runner import play
from swarmops.simulators import SIMULATORS

EXAMPLES: dict[str, dict[str, JsonValue]] = {}  # options of a simulator that cannot be built without them
SOLID = [name for name in SIMULATORS.names() if name != "ghost"]  # they all play the same game
AHEAD = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])

every_simulator = pytest.mark.parametrize("name", SIMULATORS.names())
relaxed = settings(
    deadline=None, max_examples=60, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large]
)


def build(name: str, rules: Rules, batch: Batch, maps: Sequence[WarehouseMap]) -> Simulator:
    return SIMULATORS.build(Component(name=name, options=EXAMPLES.get(name, {})))(rules, batch, maps)


def start(name: str, game: Game, **batch: int) -> tuple[Simulator, StepArrays]:
    simulator = build(name, game.rules, replace(game.batch, **batch), game.maps)
    out = StepArrays.allocate(simulator.batch.envs, game.rules.robots, game.rules.sensor_range, rware=True)
    simulator.reset(out)
    return simulator, out


def digests(simulator: Simulator) -> list[int]:
    return [simulator.digest(env) for env in range(simulator.batch.envs)]


def lent(arrays: StepArrays) -> dict[str, NDArray[Any]]:
    return {field.name: getattr(arrays, field.name) for field in fields(arrays)}


@pytest.fixture
def game(drawn_maps: dict[str, WarehouseMap]) -> Game:
    """Three warehouses with two maps of different size, in the closed loop of RWARE."""
    rules = Rules(robots=3, open_orders=2, episode_steps=20)
    actions = np.random.default_rng(3).choice(5, p=[0.05, 0.6, 0.1, 0.1, 0.15], size=(20, 3, 3)).astype(np.uint8)
    return Game(rules, Batch(3, 7, 11, 13), [drawn_maps["open"], drawn_maps["crowded"]], actions)


# --- memory -----------------------------------------------------------------------------------------------------------


@every_simulator
def test_reset_writes_what_the_robots_see_and_nothing_else(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    arrays = lent(StepArrays.allocate(3, 3, 1, rware=True))
    for array in arrays.values():
        array.fill(1)
    simulator.restart(1, 0)
    simulator.reset(StepArrays(**arrays), np.array([False, False, False]))
    for field in ("window", "allowed", "rware"):
        np.testing.assert_array_equal(arrays[field], getattr(out, field))  # of everybody, not only of the marked ones
    for field in ("events", "reward", "wait", "truncated"):
        assert (arrays[field] == 1).all()


@every_simulator
def test_a_field_that_nobody_lends_changes_nothing(name: str, game: Game) -> None:
    (whole, out), (bare, _) = start(name, game), start(name, game)
    names = list(lent(out))
    for t, actions in enumerate(game.actions):
        only = names[t % len(names)]
        part = StepArrays(**{only: np.ones_like(lent(out)[only])})
        whole.step(actions, out)
        bare.step(actions, part)
        np.testing.assert_array_equal(lent(part)[only], lent(out)[only])
        assert digests(bare) == digests(whole)


@every_simulator
@pytest.mark.parametrize("field", [field.name for field in fields(StepArrays)])
def test_an_array_of_another_kind_is_an_error(name: str, field: str, game: Game) -> None:
    simulator, out = start(name, game)
    before, right = digests(simulator), lent(out)[field]
    other = np.zeros(right.shape, np.float64)
    long = np.zeros((*right.shape[:-1], right.shape[-1] + 1), right.dtype)
    apart = np.zeros((*right.shape, 2), right.dtype)
    fixed = right.copy()
    fixed.setflags(write=False)
    for wrong in (other, long, apart[..., 0], fixed):
        with pytest.raises((TypeError, ValueError)):
            simulator.step(game.actions[0], replace(out, **{field: wrong}))
        with pytest.raises((TypeError, ValueError)):
            simulator.reset(replace(out, **{field: wrong}))
    assert digests(simulator) == before


@every_simulator
def test_actions_of_another_kind_are_an_error(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    before, right = digests(simulator), game.actions[0]
    for wrong in (right.astype(np.int64), right[:2], right.ravel(), np.asfortranarray(right)):
        with pytest.raises((TypeError, ValueError)):
            simulator.step(wrong, out)
    for mask in (np.ones(3, np.uint8), np.ones(2, np.bool_)):
        with pytest.raises((TypeError, ValueError)):
            simulator.reset(out, mask)  # pyright: ignore[reportArgumentType]
    assert digests(simulator) == before


@every_simulator
def test_nobody_writes_in_the_state(name: str, game: Game) -> None:
    state = start(name, game)[0].state
    for field in ("episode", "step", "rejected", "cells", "headings", "loads", "busy", "energy", "shelf_cells"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(state, field)[0] = 0
    for field in ("shelf_since", "codes", "counters"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(state, field)[0] = 0


# --- episodes ---------------------------------------------------------------------------------------------------------


@every_simulator
def test_an_episode_starts_and_ends_when_it_is_told(name: str, game: Game) -> None:
    simulator = build(name, game.rules, game.batch, game.maps)
    out = StepArrays.allocate(3, 3, 1)
    assert out.truncated is not None
    with pytest.raises(RuntimeError, match="reset"):
        simulator.step(game.actions[0], out)
    with pytest.raises(RuntimeError, match="reset"):
        simulator.reset(out, np.array([True, True, False]))
    simulator.reset(out)
    assert simulator.state.episode.tolist() == [0, 0, 0]
    for t, actions in enumerate(game.actions):
        assert simulator.state.step.tolist() == [t] * 3
        simulator.step(actions, out)
        assert out.truncated.tolist() == [t + 1 == game.rules.episode_steps] * 3
    last = digests(simulator)
    simulator.reset(out, np.array([True, False, True]))
    assert simulator.state.episode.tolist() == [1, 0, 1]
    assert simulator.state.step.tolist() == [0, 20, 0]
    assert simulator.digest(1) == last[1]
    rest = digests(simulator)
    with pytest.raises(RuntimeError, match="over"):
        simulator.step(game.actions[0], out)
    assert digests(simulator) == rest  # the two that could have gone on did not


@every_simulator
def test_any_episode_can_be_reached_without_playing_the_others(name: str, game: Game) -> None:
    (played, out), (jumped, _) = start(name, game), start(name, game)
    for _ in range(4):
        played.reset(out)
    for env in range(3):
        jumped.restart(env, 4)
    assert digests(jumped) == digests(played)
    assert jumped.state.episode.tolist() == [4, 4, 4]
    jumped.reset(out)  # and from there, one after another
    assert jumped.state.episode.tolist() == [5, 5, 5]
    with pytest.raises((IndexError, ValueError)):
        jumped.restart(3, 0)
    with pytest.raises((IndexError, ValueError)):
        jumped.restart(-1, 0)
    with pytest.raises(ValueError, match="episode"):
        jumped.restart(0, -1)


@every_simulator
@relaxed
@given(game=games(maps=3, envs=4))
def test_a_warehouse_does_not_depend_on_its_batch(name: str, game: Game) -> None:
    """Alone, among others of any size, or shared out among threads: the same episode, number by number."""
    whole, out = start(name, game)
    threaded, _ = start(name, game, threads=3)
    alone = [start(name, game, envs=1, first_env=game.batch.first_env + env) for env in range(4)]
    for actions in [None, *game.actions]:
        if actions is not None:
            whole.step(actions, out)
            threaded.step(actions, StepArrays())
        assert digests(threaded) == digests(whole)
        for env, (one, mine) in enumerate(alone):
            if actions is not None:
                one.step(actions[env : env + 1], mine)
            assert one.digest(0) == whole.digest(env)
            assert one.orders(0).tolist() == whole.orders(env).tolist()
            for field, array in lent(mine).items():
                np.testing.assert_array_equal(array[0], getattr(out, field)[env], err_msg=field)


@every_simulator
def test_the_digest_says_which_shelf_is_asked_for(name: str) -> None:
    """With one order, the starts of two demands only differ in its shelf."""
    floor, shelves = WarehouseMap.from_rows("row", ["XXXX.G"]), dict[int, set[int]]()
    for seed in range(30):
        simulator = build(name, Rules(robots=1, open_orders=1), Batch(demand_seed=seed), [floor])
        simulator.reset(StepArrays())
        shelves.setdefault(simulator.digest(0), set()).add(int(simulator.orders(0)[0, 0]))
    assert sorted(map(list, shelves.values())) == [[0], [1], [2], [3]]


@every_simulator
@relaxed
@given(game=games(maps=2, envs=2))
def test_an_episode_starts_where_its_draws_say(name: str, game: Game) -> None:
    """The draws are those of the native core: whoever knows the seeds knows where everybody starts."""
    simulator, _ = start(name, game)
    batch, rules, layout = game.batch, game.rules, simulator.layout
    env = np.arange(batch.first_env, batch.first_env + 2, dtype=np.uint64)
    zero = np.zeros(2, np.uint64)
    for e in range(2):
        floor = game.maps[(batch.first_env + e) % len(game.maps)]
        free = [layout.cell(*map(int, cell)) for cell in np.argwhere(floor.flags != Cell.WALL)]
        chosen = _core.draw(batch.seed, env, zero, zero, Use.START, rules.robots)[e].tolist()
        for robot, bits in enumerate(chosen):
            other = robot + (bits * (len(free) - robot) >> 64)
            free[robot], free[other] = free[other], free[robot]
        assert simulator.state.cells[e].tolist() == free[: rules.robots]
        turns = _core.draw(batch.seed, env, zero, zero, Use.HEADING, rules.robots)[e].tolist()
        assert simulator.state.headings[e].tolist() == [bits * 4 >> 64 for bits in turns]
        shelves = [layout.cell(*map(int, cell)) for cell in np.argwhere(floor.flags == Cell.STORAGE)]
        tail = simulator.state.shelf_cells.shape[1] - len(shelves)
        assert simulator.state.shelf_cells[e].tolist() == shelves + [NONE] * tail
        asked: list[int] = []
        if rules.arrivals_per_step is None:
            sequence = _core.draw(batch.demand_seed, env, zero, zero, Use.REQUEST, 1000)[e].tolist()
            asked = list(dict.fromkeys(bits * len(shelves) >> 64 for bits in sequence))[: rules.open_orders]
        assert simulator.orders(e).tolist() == [[shelf, 0] for shelf in sorted(asked)]


# --- rules ------------------------------------------------------------------------------------------------------------


def places(simulator: Simulator, cells: NDArray[np.uint16]) -> NDArray[np.int64]:
    """[N, 2]: rows and columns. The tail of NONE of a map with fewer shelves is left out."""
    return np.array([simulator.layout.position(cell) for cell in cells.tolist() if cell != NONE]).reshape(-1, 2)


def same_cell(some: NDArray[np.int64], others: NDArray[np.int64]) -> NDArray[np.bool_]:
    """[N, M]: which of the first ones are in the cell of which of the second ones."""
    return (some[:, None] == others[None]).all(axis=-1)


class Look:
    """A copy of what there is in the only warehouse of a simulator."""

    def __init__(self, simulator: Simulator) -> None:
        state = simulator.state
        self.cells, self.shelves = places(simulator, state.cells[0]), places(simulator, state.shelf_cells[0])
        self.headings, self.loads = state.headings[0].astype(np.int64), state.loads[0].tolist()
        self.resting = np.array([shelf not in self.loads for shelf in range(len(self.shelves))])
        self.orders: list[list[int]] = simulator.orders(0).tolist()


@every_simulator
@relaxed
@given(game=games())
def test_robots_move_as_the_rules_say(name: str, game: Game) -> None:
    """What holds in every step, written from the rules and not from how a simulator applies them."""
    simulator, out = start(name, game)
    flags, before = game.maps[0].flags, Look(simulator)
    for actions in game.actions[:, 0]:
        simulator.step(actions[None], out)
        assert out.events is not None
        events, now = out.events[0], Look(simulator)
        ahead, moved = before.cells + AHEAD[before.headings], (events & Event.MOVED) != 0
        np.testing.assert_array_equal(now.cells, np.where(moved[:, None], ahead, before.cells))
        assert (flags[tuple(now.cells.T)] != Cell.WALL).all()
        turned = np.where(actions == Action.LEFT, 3, 1) * ((events & Event.TURNED) != 0)
        np.testing.assert_array_equal(now.headings, (before.headings + turned) % 4)
        tried = (actions == Action.FORWARD) & ((events & (Event.BUSY | Event.DEPLETED)) == 0)
        np.testing.assert_array_equal(np.bitwise_count(events & (Event.MOVED | CANCELLED)), tried)  # one outcome each
        before = now


@pytest.mark.parametrize("name", SOLID)
@relaxed
@given(game=games())
def test_nobody_shares_a_cell_nor_goes_through_another(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    before = Look(simulator)
    for actions in game.actions:
        simulator.step(actions, out)
        assert out.events is not None
        events, now, ahead = out.events[0], Look(simulator), before.cells + AHEAD[before.headings]
        assert len(np.unique(now.cells, axis=0)) == game.rules.robots
        swapped = same_cell(now.cells, before.cells) & same_cell(before.cells, now.cells)
        assert not (swapped & ~np.eye(game.rules.robots, dtype=np.bool_)).any()

        # Nobody waits for a cell that ends up empty, nor enters, without `following`, one that was taken.
        full, was_full = same_cell(ahead, now.cells).any(axis=1), same_cell(ahead, before.cells).any(axis=1)
        moved, lost = (events & Event.MOVED) != 0, (events & Event.LOST_RACE) != 0
        held = (events & (Event.SWAP | Event.QUEUED | Event.DRAGGED)) != 0
        assert full[lost].all()
        assert (full if game.rules.following else was_full)[held].all()
        assert game.rules.following or not was_full[moved].any()
        before = now


@every_simulator
@relaxed
@given(game=games())
def test_a_shelf_goes_with_its_robot_or_rests_in_storage(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    flags, before = game.maps[0].flags, Look(simulator)
    for actions in game.actions:
        simulator.step(actions, out)
        assert out.events is not None
        now = Look(simulator)
        for robot, (had, has, events) in enumerate(zip(before.loads, now.loads, out.events[0].tolist(), strict=True)):
            assert bool(events & Event.LIFTED) == (had == NONE and has != NONE)
            assert bool(events & Event.STOWED) == (had != NONE and has == NONE)
            assert has in (had, NONE) or had == NONE
            assert has == NONE or (now.shelves[has] == now.cells[robot]).all()
        np.testing.assert_array_equal(now.shelves[before.resting], before.shelves[before.resting])
        rests = now.shelves[now.resting]
        assert len(np.unique(rests, axis=0)) == len(rests)
        assert (flags[tuple(rests.T)] == Cell.STORAGE).all()
        before = now


@every_simulator
@relaxed
@given(game=games())
def test_orders_add_up(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    rules, state, flags, before = game.rules, simulator.state, game.maps[0].flags, Look(simulator)
    closed = rules.arrivals_per_step is None
    for t, actions in enumerate(game.actions, start=1):
        simulator.step(actions, out)
        assert out.events is not None
        assert out.wait is not None
        assert out.reward is not None
        now, waits = Look(simulator), out.wait[0].tolist()
        served = np.flatnonzero(out.events[0] & Event.DELIVERED).tolist()
        assert out.reward[0].tolist() == [robot in served for robot in range(rules.robots)]
        assert all(wait == 0 for robot, wait in enumerate(waits) if robot not in served)
        for robot in served:
            assert flags[tuple(now.cells[robot])] == Cell.STATION
            if waits[robot]:
                before.orders.remove([now.loads[robot], t - waits[robot]])
            else:  # as in RWARE: a station opens an order for the shelf that waits at the next one, which delivers it
                assert closed
                assert rules.reissue_lifted
        assert [order for order in now.orders if order[1] < t] == before.orders
        assert now.orders == sorted(now.orders, key=lambda order: (order[1], order[0]))
        assert max((born for _, born in now.orders), default=0) <= t
        assert len(now.orders) == rules.open_orders if closed else len(now.orders) <= rules.open_orders
        assert not (closed and state.rejected[0])
        oldest = [
            min((born for asked, born in now.orders if asked == s), default=2**32 - 1) for s in range(len(now.shelves))
        ]
        assert state.shelf_since[0].tolist() == oldest
        before = now


@every_simulator
@relaxed
@given(game=games())
def test_energy_and_steps_add_up(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    capacity, deliveries = game.rules.energy.capacity, np.zeros(game.rules.robots)
    for t, actions in enumerate(game.actions, start=1):
        simulator.step(actions, out)
        assert out.reward is not None
        deliveries += out.reward[0]
        totals = simulator.state.counters[0].astype(np.int64)
        np.testing.assert_array_equal(totals[:, Counter.DELIVERED], deliveries)
        np.testing.assert_array_equal(totals[:, Counter.MOVED_EMPTY : Counter.ENERGY_SPENT].sum(axis=1), t)
        left = capacity - totals[:, Counter.ENERGY_SPENT] + totals[:, Counter.ENERGY_CHARGED]
        np.testing.assert_array_equal(simulator.state.energy[0], left)
        assert ((left >= 0) & (left <= capacity)).all()


@every_simulator
@relaxed
@given(game=games(maps=2, envs=2))
def test_the_robots_see_what_there_is(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    state, layout, side = simulator.state, simulator.layout, 2 * game.rules.sensor_range + 1
    for actions in game.actions:
        assert out.window is not None
        for e in range(2):
            floor = game.maps[(game.batch.first_env + e) % len(game.maps)].flags
            expected = np.full((layout.height + 2 * layout.border, layout.stride), Cell.WALL, np.uint16)
            expected[layout.border :, layout.border :][: floor.shape[0], : floor.shape[1]] = floor
            codes, asked = expected.reshape(-1), set(simulator.orders(e)[:, 0].tolist())
            for shelf, cell in enumerate(state.shelf_cells[e].tolist()):
                if cell != NONE:
                    codes[cell] |= Cell.SHELF | (Cell.REQUESTED if shelf in asked else 0)
            for robot in reversed(range(game.rules.robots)):  # where several share a cell, the lowest number shows
                cell, load = int(state.cells[e, robot]), Cell.LOADED if state.loads[e, robot] != NONE else 0
                codes[cell] &= Cell.ROBOT - 1
                codes[cell] |= Cell.ROBOT | load | int(state.headings[e, robot]) << HEADING_SHIFT
            np.testing.assert_array_equal(state.codes[e], expected)
            for robot, window in enumerate(out.window[e]):
                row, column = layout.position(int(state.cells[e, robot]))
                real = expected[row : row + side, column : column + side]
                seen = window != Cell.UNSEEN
                np.testing.assert_array_equal(window[seen], real[seen])
                assert seen[side // 2, side // 2]  # a robot always knows what it has underneath
                assert seen.all() or game.rules.sensor_dropout > 0
        simulator.step(actions, out)


@every_simulator
@relaxed
@given(game=games())
def test_the_mask_says_exactly_what_works(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    for actions in game.actions:
        assert out.allowed is not None
        allowed, before = out.allowed[0].tolist(), Look(simulator)
        simulator.step(actions, out)
        assert out.events is not None
        for robot, (action, events) in enumerate(zip(actions[0].tolist(), out.events[0].tolist(), strict=True)):
            if action not in Action or events & Event.FAULT:
                continue  # nobody knows that a robot is about to break down
            if action == Action.TOGGLE and (before.cells == before.cells[robot]).all(axis=1).sum() > 1:
                continue  # one of the ghosts that share a cell may get in the way of the others
            stopped = events & (Event.HIT_WALL | Event.HIT_SHELF | Event.DEPLETED | Event.BUSY)
            works = not stopped and (action != Action.TOGGLE or events & (Event.LIFTED | Event.STOWED))
            assert bool(allowed[robot] >> action & 1) == bool(action == Action.WAIT or works)


@every_simulator
def test_a_sensor_fails_as_often_as_the_rules_say(name: str, game: Game) -> None:
    rules = game.rules.model_copy(update={"sensor_dropout": 0.25, "sensor_range": 3, "episode_steps": 200})
    simulator, out = start(name, game._replace(rules=rules))
    assert out.window is not None
    failed, wait = 0, np.zeros((3, 3), np.uint8)
    for _ in range(200):
        simulator.step(wait, out)
        failed += int((out.window == Cell.UNSEEN).sum())
    tries = 200 * 9 * 48
    assert failed / tries == pytest.approx(0.25, abs=5 * (0.25 * 0.75 / tries) ** 0.5)


@every_simulator
def test_the_same_orders_come_in_whatever_the_robots_do(name: str, game: Game) -> None:
    rules = game.rules.model_copy(update={"arrivals_per_step": 0.7, "open_orders": 1000, "episode_steps": 60})
    opened: list[list[set[tuple[int, int]]]] = []
    for seed, robots in ((0, 1), (1, 4)):
        other = game._replace(rules=rules.model_copy(update={"robots": robots}), batch=replace(game.batch, seed=seed))
        simulator, _ = start(name, other)
        seen = [set[tuple[int, int]]() for _ in range(3)]
        actions = np.random.default_rng(seed).integers(0, 5, (60, 3, robots), np.uint8)
        for step in actions:
            simulator.step(step, StepArrays())
            for env, orders in enumerate(seen):
                orders.update((shelf, born) for shelf, born in simulator.orders(env).tolist())
        opened.append(seen)
    assert opened[0] == opened[1]
    assert all(len(orders) > 20 for orders in opened[0])


@every_simulator
@pytest.mark.parametrize("arrivals", [None, 0.1])
def test_two_controllers_get_the_same_orders(name: str, arrivals: float | None) -> None:
    """Whoever compares them needs that. One goes for the orders, and the other one now and then does something else."""
    floor = WarehouseMap.from_rows("one station", ["XX.XX", ".....", "XX.XX", "..G.."])
    # In a closed loop, with one order at a time only repetitions are left out, whatever the robots carry.
    most = 1 if arrivals is None else 1000
    rules = Rules(robots=2, open_orders=most, arrivals_per_step=arrivals, reissue_lifted=True, episode_steps=300)
    suite = Suite(
        name="orders",
        split="demo",
        maps=(floor.name,),
        fingerprints=(floor.fingerprint,),
        rules=rules,
        episodes_per_map=1,
        first_env=5,
        seed=11,
        demand_seed=13,
    )
    asked, ended = list[list[tuple[int, int]]](), list[list[int]]()
    for controller in (CONTROLLERS.build(Component(name="uncoordinated")), Restless()):
        simulator = build(name, rules, Batch(1, suite.first_env, suite.seed, suite.demand_seed), [floor])
        [trace] = play(simulator, DISPATCHERS.build(Component(name="nearest")), controller, suite)
        orders = trace.orders[np.lexsort(trace.orders.T[:2])]
        if arrivals is None:
            orders[:, 1] = 0  # when it appears does depend on them
        asked.append([(shelf, born) for shelf, born, *_ in orders.tolist()])
        ended.append(orders[:, 2].tolist())
    both = min(map(len, asked))
    assert both > 5
    assert ended[0][:both] != ended[1][:both]  # they have not done the same
    assert asked[0][:both] == asked[1][:both]
    assert arrivals is None or len(asked[0]) == len(asked[1])


@pytest.mark.parametrize("name", SOLID)
def test_a_given_priority_settles_the_ties(name: str) -> None:
    """Three robots around the only free cell, which all of them want."""
    floor = WarehouseMap.from_rows("fork", ["X.G", "#.#"])
    towards = {(0, 0): Heading.EAST, (0, 2): Heading.WEST, (1, 1): Heading.NORTH}
    rules = Rules(robots=3, open_orders=1, arrivals_per_step=0.0, tie=Tie.GIVEN)
    out, winners = StepArrays.allocate(1, 3, 1), list[int]()
    for env in range(40):
        simulator = build(name, rules, Batch(first_env=env), [floor])
        simulator.reset(StepArrays())
        cells = [simulator.layout.position(cell) for cell in simulator.state.cells[0].tolist()]
        if set(cells) != set(towards):
            continue
        aims = np.array([[towards[cell] for cell in cells]])
        while (simulator.state.headings != aims).any():
            turns = np.where(simulator.state.headings == aims, Action.WAIT, Action.RIGHT)
            simulator.step(turns.astype(np.uint8), StepArrays())
        winner = len(winners) % 3
        simulator.set_priority(np.array([[5 if robot == winner else 7 for robot in range(3)]], np.uint32))
        simulator.step(np.full((1, 3), Action.FORWARD, np.uint8), out)
        assert out.events is not None
        assert out.events[0].tolist() == [Event.MOVED if robot == winner else Event.LOST_RACE for robot in range(3)]
        winners.append(winner)
    assert len(winners) > 3


@every_simulator
def test_a_priority_that_nobody_would_read_is_an_error(name: str, game: Game) -> None:
    simulator, _ = start(name, game)
    with pytest.raises(ValueError, match="given"):
        simulator.set_priority(np.zeros((3, 3), np.uint32))
    given, _ = start(name, game._replace(rules=game.rules.model_copy(update={"tie": Tie.GIVEN})))
    for wrong in (np.zeros((3, 3), np.int64), np.zeros((3, 2), np.uint32)):
        with pytest.raises((TypeError, ValueError)):
            given.set_priority(wrong)  # pyright: ignore[reportArgumentType]


# --- distances and copies ---------------------------------------------------------------------------------------------


@every_simulator
@relaxed
@given(data=st.data(), game=games(maps=2), loaded=st.booleans(), turns=st.booleans())
def test_distances_are_those_of_the_core(
    name: str, data: st.DataObject, game: Game, *, loaded: bool, turns: bool
) -> None:
    simulator, out = start(name, game)
    layout = simulator.layout
    row, column = data.draw(st.integers(0, layout.height - 1)), data.draw(st.integers(0, layout.width - 1))
    for index, floor in enumerate(game.maps):
        height, width = floor.flags.shape
        found = simulator.distances(layout.cell(row, column), loaded=loaded, map_index=index, turns=turns)
        assert (found.shape, found.dtype) == ((layout.height, layout.width, 4), np.uint16)
        expected = np.full_like(found, NONE)
        if row < height and column < width:
            expected[:height, :width] = _core.distances(floor.flags, (row, column), loaded=loaded, turns=turns)
        np.testing.assert_array_equal(found, expected)

    for actions in game.actions:
        simulator.step(actions, out)
    floor = game.maps[game.batch.first_env % len(game.maps)]
    height, width = floor.flags.shape
    resting = np.zeros(floor.flags.shape, np.bool_)
    for shelf, cell in enumerate(simulator.state.shelf_cells[0].tolist()):
        if cell != NONE and shelf not in simulator.state.loads[0]:
            resting[layout.position(cell)] = True
    if row < height and column < width:
        found = simulator.distances(layout.cell(row, column), loaded=loaded, turns=turns, env=0)
        expected = _core.distances(floor.flags, (row, column), loaded=loaded, turns=turns, resting=resting)
        np.testing.assert_array_equal(found[:height, :width], expected)


@every_simulator
def test_a_question_about_what_is_not_there_is_an_error(name: str, game: Game) -> None:
    simulator, _ = start(name, game)
    questions: list[Callable[[], object]] = [
        lambda: simulator.distances(0, loaded=False),  # the border is no goal
        lambda: simulator.distances(10**6, loaded=False),
        lambda: simulator.distances(simulator.layout.cell(0, 0), loaded=False, map_index=2),
        lambda: simulator.distances(simulator.layout.cell(0, 0), loaded=False, env=3),
        lambda: simulator.orders(3),
        lambda: simulator.digest(-1),
        lambda: simulator.snapshot(3),
    ]
    for question in questions:
        with pytest.raises((IndexError, ValueError)):
            question()


@every_simulator
@relaxed
@given(game=games(maps=2, envs=3), data=st.data())
def test_a_copy_goes_on_with_the_same_episode(name: str, data: st.DataObject, game: Game) -> None:
    simulator, out = start(name, game)
    cut = data.draw(st.integers(0, game.rules.episode_steps - 1))
    for actions in game.actions[:cut]:
        simulator.step(actions, out)
    copy, totals = simulator.snapshot(1), simulator.state.counters[1].copy()
    alone = build(name, game.rules, replace(game.batch, envs=1, first_env=game.batch.first_env + 1), game.maps)
    alone.restore(0, copy)  # it had not even started
    assert (alone.state.counters[0] == totals).all()
    ends = list[list[int]]()
    for _ in range(2):
        path = list[int]()
        for actions in game.actions[cut:]:
            simulator.step(actions, out)
            path.append(simulator.digest(1))
        ends.append(path)
        for env in range(3):
            if env != 1:
                simulator.restart(env, 0)
        simulator.restore(1, copy)
    assert ends[0] == ends[1]
    for actions in game.actions[cut:]:
        alone.step(actions[1:2], StepArrays())
    assert alone.digest(0) == ends[0][-1]


@every_simulator
def test_a_copy_from_somewhere_else_is_refused(name: str, game: Game) -> None:
    simulator, out = start(name, game)
    for actions in game.actions[:9]:
        simulator.step(actions, out)
    copy, before = simulator.snapshot(0), digests(simulator)
    flipped = [bytearray(copy) for _ in range(8)]
    for k, damaged in enumerate(flipped):
        damaged[k * (len(copy) - 1) // 7] ^= 4
    for damaged in (b"", b"{}", copy[:-1], copy[: len(copy) // 2], copy + b" ", *map(bytes, flipped)):
        with pytest.raises(ValueError, match="copy"):
            simulator.restore(0, damaged)
    with pytest.raises(ValueError, match="copy"):
        simulator.restore(2, copy)  # the same map, but another warehouse
    others = [
        game._replace(rules=game.rules.model_copy(update={"open_orders": 1})),
        game._replace(batch=replace(game.batch, seed=12)),
        game._replace(batch=replace(game.batch, demand_seed=12)),
        game._replace(maps=game.maps[::-1]),
    ]
    for other in others:
        with pytest.raises(ValueError, match="copy"):
            start(name, other)[0].restore(0, copy)
    assert digests(simulator) == before


# --- batches that cannot be -------------------------------------------------------------------------------------------


@every_simulator
def test_what_cannot_be_played_is_refused(name: str, drawn_maps: dict[str, WarehouseMap]) -> None:
    rules = Rules(robots=2, open_orders=2)
    floor = drawn_maps["walls"]  # 17 cells without a wall, 4 of them with a shelf
    wide = WarehouseMap("wide", np.tile(np.array([[2, 4]], np.uint8), (250, 130)))
    refused: list[tuple[str, Rules, Batch, list[WarehouseMap]]] = [
        ("at least one", rules, Batch(), []),
        ("at least one", rules, Batch(envs=0), [floor]),
        ("at least one", rules, Batch(threads=0), [floor]),
        ("numbered", rules, Batch(first_env=-1), [floor]),
        ("numbered", rules, Batch(first_env=2**64), [floor]),
        ("seed", rules, Batch(seed=-1), [floor]),
        ("seed", rules, Batch(demand_seed=2**64), [floor]),
        ("16 bits", rules, Batch(), [wide]),
        ("do not fit", Rules(robots=18, open_orders=2, reissue_lifted=True), Batch(), [floor]),
        ("5 shelves", Rules(robots=2, open_orders=3), Batch(), [floor]),  # all of them asked for or in the air
        ("5 shelves", Rules(robots=2, open_orders=4, reissue_lifted=True), Batch(), [floor]),
    ]
    for reason, asked, batch, maps in refused:
        with pytest.raises(ValueError, match=reason):
            build(name, asked, batch, maps)
    for most in (Rules(robots=17, open_orders=3, reissue_lifted=True), Rules(robots=1, open_orders=3), rules):
        build(name, most, Batch(), [floor]).reset(StepArrays())


# --- the same game ----------------------------------------------------------------------------------------------------


# One number for each loop: 150 steps of 4 warehouses with 2 maps, where everything that can happen does.
GOLDEN = {"closed": "bdca300618e72d70", "open": "bf971602c88f65a5"}


@pytest.mark.parametrize("name", SOLID)
@pytest.mark.parametrize("loop", GOLDEN)
def test_the_rules_have_not_changed(name: str, loop: str) -> None:
    """If these numbers change, so does every recorded episode, and `rules_version` has to go up."""
    rules = Rules(
        robots=5,
        open_orders=2 if loop == "closed" else 4,
        arrivals_per_step=None if loop == "closed" else 0.6,
        reissue_lifted=True,
        episode_steps=150,
        energy=Energy(capacity=100, charge=40),
        lift_steps=2,
        service_steps=1,
        fault_probability=0.02,
        fault_steps=3,
        sensor_dropout=0.1,
    )
    plans = (("XGX.C", "G...G", "XG#.X"), ("GX.XG", ".CGX."))
    maps = [WarehouseMap.from_rows("golden", rows) for rows in plans]
    simulator = build(name, rules, Batch(4, 5, 17, 19), maps)
    out, summary = StepArrays.allocate(4, 5, 1, rware=True), hashlib.sha256()
    zero = np.zeros(1, np.uint64)
    draws = _core.draw(23, zero, zero, zero, Use.POLICY, 150 * 4 * 5).reshape(150, 4, 5)
    simulator.reset(out)
    for actions in np.array([1, 1, 1, 1, 1, 2, 3, 4, 4, 0], np.uint8)[draws % 10]:
        simulator.step(actions, out)
        for array in (np.array(digests(simulator), np.uint64), *lent(out).values(), simulator.state.counters):
            summary.update(array.tobytes())
    assert (simulator.state.counters.sum(axis=(0, 1)) > 0).all()
    assert (simulator.state.rejected > 0).all() == (loop == "open")
    assert simulator.rules_version == 1
    assert summary.hexdigest()[:16] == GOLDEN[loop]
