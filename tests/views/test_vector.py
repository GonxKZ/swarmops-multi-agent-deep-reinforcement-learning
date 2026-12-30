"""Many warehouses for whoever uses Gymnasium. What it shows and what it plays has to be what the simulator says."""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pytest
from gymnasium.vector import AutoresetMode
from gymnasium.wrappers.vector import RecordEpisodeStatistics
from numpy.typing import NDArray

from swarmops import dispatchers
from swarmops.contracts.config import Component, Strict
from swarmops.contracts.control import Dispatcher, Goals, ObservationSpec
from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import Task
from swarmops.contracts.simulation import Simulator, StepArrays
from swarmops.maps.catalogue import load_suite, open_suite
from swarmops.observer import Observer
from swarmops.registry import Registry
from swarmops.simulators import SIMULATORS
from swarmops.views.vector import WarehouseVectorEnv

STEPS = 12


def short(name: str, **rules: object) -> Suite:
    """One of the suites, with episodes that end soon."""
    suite = load_suite(name)
    return suite.model_copy(update={"rules": suite.rules.model_copy(update={"episode_steps": STEPS} | rules)})


def moves(*shape: int, seed: int = 0) -> NDArray[np.int64]:
    """[steps, warehouses, robots]: two steps forward out of three."""
    return np.random.default_rng(seed).choice(5, p=[0.05, 0.6, 0.1, 0.1, 0.15], size=(STEPS, *shape))


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("name", ["rware-tiny-4", "battery"])
def test_it_shows_what_a_policy_would_see(name: str, level: Literal[1, 2, 3]) -> None:
    suite, spec = short(name), ObservationSpec(level=level)
    envs = WarehouseVectorEnv(suite, 3, first=2, spec=spec)
    simulator = open_suite(suite, SIMULATORS.build(Component(name="reference")), first=2, count=3)
    dispatcher, observer = dispatchers.DISPATCHERS.build(Component(name="nearest")), Observer(simulator, spec)
    step, goals = StepArrays.allocate(3, suite.rules.robots, 1), Goals.allocate(3, suite.rules.robots)
    wanted = observer.attach(step)
    shown, info = envs.reset()
    simulator.reset(step)
    dispatcher.reset(simulator)
    for t, actions in enumerate(moves(3, suite.rules.robots), start=1):
        dispatcher.assign(simulator, goals)
        observer.complete(goals, wanted)
        assert envs.observation_space.contains(shown)
        for key, value in shown.items():
            np.testing.assert_array_equal(value, getattr(wanted, key), err_msg=key)
        assert set(shown) == {"window", "body", "marks", *["route"][: level - 1], *["position"][: level - 2]}
        assert wanted.allowed.tolist() == (info["action_mask"] << np.arange(5)).sum(axis=-1).tolist()
        shown, reward, ended, cut, info = envs.step(actions)
        simulator.step(actions.astype(np.uint8), step)
        assert step.reward is not None
        assert info["robot_reward"].tolist() == step.reward.tolist()
        assert reward.tolist() == step.reward.sum(axis=1).tolist()
        assert not ended.any()
        assert cut.tolist() == [t == STEPS] * 3
        assert [envs.simulator.digest(env) for env in range(3)] == [simulator.digest(env) for env in range(3)]


def test_the_wrapper_of_statistics_works_with_a_reset_by_mask() -> None:
    warehouses = WarehouseVectorEnv(short("rware-tiny-2"), 4)
    envs = RecordEpisodeStatistics(warehouses)
    envs.reset(seed=3)
    warehouses.action_space.seed(3)
    episodes = 0
    for t in range(3 * STEPS):
        _, _, _, cut, info = envs.step(warehouses.action_space.sample())
        assert cut.all() == ((t + 1) % STEPS == 0)
        if cut.any():
            episodes += int(cut.sum())
            assert info["episode"]["l"].tolist() == [STEPS] * 4
            envs.reset(options={"reset_mask": cut})
    assert episodes == 12
    assert envs.episode_count == 12


def test_only_the_marked_warehouses_start_again() -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 3)
    envs.reset(seed=1)
    for actions in moves(3, 4)[:5]:
        envs.step(actions)
    before = [envs.simulator.digest(env) for env in range(3)]
    shown, _ = envs.reset(options={"reset_mask": np.array([False, True, False])})
    assert envs.observation_space.contains(shown)
    after = [envs.simulator.digest(env) for env in range(3)]
    assert [one == other for one, other in zip(before, after, strict=True)] == [True, False, True]
    assert envs.simulator.state.episode.tolist() == [0, 1, 0]
    assert envs.simulator.state.step.tolist() == [5, 0, 5]


@pytest.mark.parametrize(
    ("mask", "started"), [([True, False, True], [1, 0, 1]), (np.zeros(3, np.bool_), [0, 0, 0]), (None, [1, 1, 1])]
)
def test_the_mask_can_be_a_list_or_mark_nobody(mask: object, started: list[int]) -> None:
    envs = WarehouseVectorEnv(short("demo"), 3)
    envs.reset()
    envs.reset(options={"reset_mask": mask})
    assert envs.simulator.state.episode.tolist() == started


@pytest.mark.parametrize("mask", [[True], [1, 0, 1], np.ones((3, 1), np.bool_), "all"])
def test_another_mask_is_an_error(mask: object) -> None:
    envs = WarehouseVectorEnv(short("demo"), 3)
    envs.reset()
    with pytest.raises((TypeError, ValueError), match="mask"):
        envs.reset(options={"reset_mask": mask})
    assert envs.simulator.state.episode.tolist() == [0, 0, 0]


def test_it_never_starts_again_by_itself() -> None:
    envs = WarehouseVectorEnv(short("demo"), 1)
    assert envs.metadata["autoreset_mode"] is AutoresetMode.DISABLED
    envs.reset()
    for actions in moves(1, 2):
        envs.step(actions)
    with pytest.raises(RuntimeError, match="reset"):
        envs.step(np.zeros((1, 2), np.int64))


def test_a_seed_starts_from_the_beginning_and_no_seed_goes_on() -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 2)

    def starts(**arguments: Any) -> list[int]:
        envs.reset(**arguments)
        return [envs.simulator.digest(env) for env in range(2)]

    of_the_suite = starts()
    first, second = starts(seed=9), starts()
    assert len({*of_the_suite, *first, *second}) == 6
    assert [starts(seed=9), starts()] == [first, second]
    with pytest.raises(ValueError, match="reset_mask"):
        envs.reset(seed=9, options={"reset_mask": np.array([True, False])})


class Homes:
    """A dispatcher that remembers where every robot started its episode, and sends it back there."""

    cells: NDArray[np.uint16]

    def reset(self, simulator: Simulator, mask: NDArray[np.bool_] | None = None) -> None:
        now = simulator.state.cells.copy()
        self.cells = now if mask is None else np.where(mask[:, None], now, self.cells)

    def assign(self, simulator: Simulator, goals: Goals) -> None:
        del simulator
        goals.task[:], goals.cell[:] = Task.CHARGE, self.cells

    def state_dict(self) -> dict[str, NDArray[Any]]:
        return {"cells": self.cells}

    def load_state_dict(self, state: Mapping[str, NDArray[Any]]) -> None:
        self.cells = state["cells"]


def test_the_dispatcher_hears_which_warehouses_have_started_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """`nearest` decides every step afresh and would not notice. The next ones will remember who goes for what."""
    homes, registry = Homes(), Registry[Dispatcher]("swarmops.dispatchers")
    registry.add("homes", Strict)(lambda _: homes)
    monkeypatch.setattr(dispatchers, "DISPATCHERS", registry)
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 2, dispatcher=Component(name="homes"))
    envs.reset(seed=5)
    first = envs.simulator.state.cells.tolist()
    for actions in moves(2, 4):
        envs.step(actions)
    assert homes.cells.tolist() == first
    envs.reset(options={"reset_mask": [False, True]})
    assert homes.cells.tolist() == [first[0], envs.simulator.state.cells[1].tolist()]
    envs.reset()
    assert homes.cells.tolist() == envs.simulator.state.cells.tolist()


def test_only_the_observation_changes_afterwards() -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 2)
    shown, info = envs.reset(seed=0)
    kept = [info["action_mask"]]
    seen = {name: array.copy() for name, array in shown.items()}
    for actions in moves(2, 4):
        _, reward, ended, cut, info = envs.step(actions)
        kept += [reward, ended, cut, info["action_mask"], info["robot_reward"]]
    memory: list[Any] = [value for value in vars(envs).values() if isinstance(value, np.ndarray)]
    assert memory
    assert not any(np.shares_memory(one, other) for one in kept for other in memory)
    assert not all(np.array_equal(shown[name], seen[name]) for name in seen)


def test_the_window_is_as_wide_as_the_sensor_of_the_suite() -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4", sensor_range=2), 2, threads=2)
    shown, _ = envs.reset()
    assert shown["window"].shape == (2, 4, 5, 5)
    assert envs.observation_space.contains(shown)
    assert envs.simulator.batch.threads == 2


def test_a_list_of_actions_is_as_good_as_an_array() -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 2)
    ends = list[list[int]]()
    for actions in ([[1, 1, 2, 4], [0, 3, 1, 1]], np.array([[1, 1, 2, 4], [0, 3, 1, 1]])):
        envs.reset(seed=1)
        envs.step(actions)  # pyright: ignore[reportArgumentType]
        ends.append([envs.simulator.digest(env) for env in range(2)])
    assert ends[0] == ends[1]


@pytest.mark.parametrize(
    "actions",
    [
        np.full((2, 4), 5),
        np.full((2, 4), -1),
        np.full((2, 4), 257),  # cut to eight bits it would be a step forward
        np.zeros((2, 3), np.int64),
        np.zeros(8, np.int64),
        np.zeros((2, 4)),
        [[0, 1, 2, 5], [0, 1, 2, 3]],
        None,
    ],
)
def test_what_is_not_an_action_is_an_error(actions: NDArray[Any]) -> None:
    envs = WarehouseVectorEnv(short("rware-tiny-4"), 2)
    envs.reset()
    before = [envs.simulator.digest(env) for env in range(2)]
    with pytest.raises(ValueError, match=r"from 0 to 4.*\(2, 4\)"):
        envs.step(actions)
    assert [envs.simulator.digest(env) for env in range(2)] == before


def test_a_test_suite_is_opened_on_purpose() -> None:
    with pytest.raises(ValueError, match="final"):
        WarehouseVectorEnv(load_suite("test-family"), 1)
    assert WarehouseVectorEnv(load_suite("test-family"), 2, final=True).num_envs == 2
