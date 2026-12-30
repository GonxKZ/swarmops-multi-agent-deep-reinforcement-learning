"""One warehouse for whoever uses PettingZoo. Its own checks go first, and then that nothing changes on the way."""

from collections.abc import Callable
from copy import deepcopy
from importlib import import_module
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from strategies import words

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import NONE, Action
from swarmops.contracts.simulation import Batch, StepArrays
from swarmops.maps.catalogue import load_map, load_suite
from swarmops.simulators import SIMULATORS
from swarmops.views.parallel import WarehouseParallelEnv
from swarmops.views.vector import WarehouseVectorEnv

STEPS = 40
ZOO: Any = import_module("pettingzoo.test")  # these do not say their types
STATE: Any = import_module("pettingzoo.test.state_test")
AEC: Any = import_module("pettingzoo.utils").parallel_to_aec


def short(name: str) -> Suite:
    suite = load_suite(name)
    return suite.model_copy(update={"rules": suite.rules.model_copy(update={"episode_steps": STEPS})})


def make(name: str = "rware-tiny-4") -> WarehouseParallelEnv:
    return WarehouseParallelEnv(short(name))


@pytest.mark.parametrize(
    "check",
    [
        lambda: ZOO.parallel_api_test(make(), num_cycles=2 * STEPS),
        lambda: ZOO.parallel_seed_test(make, num_cycles=STEPS),
        lambda: ZOO.api_test(AEC(make()), num_cycles=2 * STEPS),
        lambda: STATE.state_test(AEC(make()), make()),
        lambda: STATE.state_test(AEC(make("battery")), make("battery")),
    ],
    ids=["parallel_api_test", "parallel_seed_test", "api_test", "state_test", "state_test with several plans"],
)
def test_the_checks_of_pettingzoo_pass(check: Callable[[], None]) -> None:
    check()


@pytest.mark.parametrize("name", ["rware-tiny-4", "battery"])  # the plans of the second one are of several sizes
@settings(deadline=None, max_examples=3)
@given(seed=words, noise=words)
def test_the_two_views_and_the_simulator_play_the_same_episode(name: str, seed: int, noise: int) -> None:
    suite, scenario = short(name), 3
    robots, vector = WarehouseParallelEnv(suite, scenario), WarehouseVectorEnv(suite, 2, first=scenario)
    alone = SIMULATORS.build(Component(name="reference"))(
        suite.rules,
        Batch(1, suite.first_env + scenario, seed, seed),
        [load_map(suite.maps[scenario % len(suite.maps)])],
    )
    step = StepArrays.allocate(1, suite.rules.robots, 1)
    alone.reset(step)
    seen, about = robots.reset(seed=seed)
    batch, info = vector.reset(seed=seed)
    choose = np.random.default_rng(noise)
    for t in range(1, STEPS + 1):
        for n, robot in enumerate(robots.agents):
            assert {key: value.tolist() for key, value in seen[robot].items()} == {
                key: value[0, n].tolist() for key, value in batch.items()
            }
            assert about[robot]["action_mask"].tolist() == info["action_mask"][0, n].tolist()
        actions = choose.choice(5, p=[0.05, 0.6, 0.1, 0.1, 0.15], size=(2, suite.rules.robots))
        seen, reward, _, cut, about = robots.step(dict(zip(robots.agents, actions[0].tolist(), strict=True)))
        batch, _, _, _, info = vector.step(actions)
        alone.step(actions[:1].astype(np.uint8), step)
        assert step.reward is not None
        assert list(reward.values()) == step.reward[0].tolist() == info["robot_reward"][0].tolist()
        assert set(cut.values()) == {t == STEPS}
        assert robots.simulator.digest(0) == vector.simulator.digest(0) == alone.digest(0)
    assert robots.agents == []


def test_what_it_gives_does_not_change_afterwards() -> None:
    env = WarehouseParallelEnv(short("rware-tiny-4"))
    kept = (*env.reset(seed=0), env.state())
    before = deepcopy(kept)
    for _ in range(5):
        env.step(dict.fromkeys(env.agents, int(Action.RIGHT)))
    np.testing.assert_equal(kept, before)
    now = (*env.reset(seed=1), env.state())
    for then, later in zip(kept, now, strict=True):
        with pytest.raises(AssertionError):
            np.testing.assert_equal(then, later)


def test_the_state_is_all_that_changes_in_the_warehouse() -> None:
    env = WarehouseParallelEnv(short("battery"))
    stored = sum(row.count("X") for row in load_map("battery-000").rows)
    env.reset(seed=4)
    for number, robot in enumerate(env.agents):
        env.action_space(robot).seed(number)
    for _ in range(STEPS):
        there, view, simulator = env.state(), env.simulator.state, env.simulator
        robots, shelves = there[: 6 * 12].reshape(12, 6), there[6 * 12 :].reshape(-1, 3)
        assert len(shelves) > stored  # there is room for those of the largest plan of the suite
        assert np.unique(shelves[stored:]).tolist() == [-1]
        shelves = shelves[:stored]
        assert env.state_space.contains(there)
        assert [simulator.layout.cell(*place) for place in robots[:, :2].tolist()] == view.cells[0].tolist()
        assert robots[:, 2].tolist() == view.headings[0].tolist()
        assert np.where(robots[:, 3] == -1, NONE, robots[:, 3]).tolist() == view.loads[0].tolist()
        assert robots[:, 4:].tolist() == np.stack([view.energy[0], view.busy[0]], axis=1).tolist()
        rest = [simulator.layout.cell(*place) for place in shelves[:, :2].tolist()]
        assert rest == view.shelf_cells[0, :stored].tolist()
        waiting = {shelf: int(view.step[0]) - since for shelf, since in simulator.orders(0).tolist()}
        assert {shelf: age for shelf, age in enumerate(shelves[:, 2].tolist()) if age >= 0} == waiting
        env.step({robot: env.action_space(robot).sample() for robot in env.agents})


def test_before_the_first_episode_there_is_nothing_to_see() -> None:
    env = WarehouseParallelEnv(short("demo"))
    for call in (env.state, lambda: env.step({})):
        with pytest.raises(RuntimeError, match="`reset`"):
            call()
    env.reset()
    assert env.state_space.contains(env.state())


def test_all_the_scenarios_of_a_suite_have_the_same_spaces() -> None:
    one, other = (WarehouseParallelEnv(short("battery"), scenario) for scenario in (0, 2))
    assert one.simulator.maps[0].flags.shape != one.simulator.maps[2].flags.shape
    assert one.state_space == other.state_space
    assert one.possible_agents == other.possible_agents
    for robot in one.possible_agents:
        assert one.observation_space(robot) == other.observation_space(robot)
        assert one.action_space(robot) == other.action_space(robot)


def actions_of(env: WarehouseParallelEnv, **changes: Any) -> dict[str, Any]:
    return dict.fromkeys(env.agents, 0) | changes


@pytest.mark.parametrize("wrong", [5, -1, 256, 1.5, None, "1"])
def test_what_is_not_an_action_is_an_error(wrong: Any) -> None:
    env = WarehouseParallelEnv(short("rware-tiny-4"))
    env.reset()
    with pytest.raises(ValueError, match="robot_2"):
        env.step(actions_of(env, robot_2=wrong))


def test_every_robot_that_is_playing_needs_an_action() -> None:
    env = WarehouseParallelEnv(short("rware-tiny-4"))
    env.reset()
    with pytest.raises(ValueError, match="robot_3"):
        env.step(dict.fromkeys(env.agents[:3], 0))
    with pytest.raises(ValueError, match="robot_4"):
        env.step(actions_of(env, robot_4=0))


def test_when_it_is_over_there_is_nobody_left() -> None:
    env = WarehouseParallelEnv(short("demo"))
    assert env.agents == []
    env.reset()
    for _ in range(STEPS - 1):
        env.step(actions_of(env))
    *_, ended, cut, _ = env.step(actions_of(env))
    assert (ended, cut) == ({"robot_0": False, "robot_1": False}, {"robot_0": True, "robot_1": True})
    assert env.agents == []
    with pytest.raises(RuntimeError, match="reset"):
        env.step({})
    env.reset()
    assert env.agents == env.possible_agents
    assert env.simulator.state.episode.tolist() == [1]


def test_a_test_suite_is_opened_on_purpose() -> None:
    with pytest.raises(ValueError, match="final"):
        WarehouseParallelEnv(load_suite("test-family"))
    assert len(WarehouseParallelEnv(load_suite("test-family"), 319, final=True).possible_agents) == 12


def test_other_components_can_play() -> None:
    """Robots that go through each other are elsewhere before long."""
    suite, ends = short("rware-tiny-4"), set[int]()
    for simulator in ("reference", "ghost"):
        env = WarehouseParallelEnv(suite, simulator=Component(name=simulator), dispatcher=Component(name="nearest"))
        env.reset(seed=0)
        noise = np.random.default_rng(0)
        while env.agents:
            env.step({robot: int(noise.choice(5, p=[0, 0.7, 0.1, 0.1, 0.1])) for robot in env.agents})
        ends.add(env.simulator.digest(0))
    assert len(ends) == 2
    with pytest.raises(ValueError, match="'nobody' is not one of"):
        WarehouseParallelEnv(suite, dispatcher=Component(name="nobody"))
