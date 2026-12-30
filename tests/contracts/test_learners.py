"""What every registered learner has to do. A new one is tested by being there."""

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from learning.scenes import observed, plain, play, scene, score, useful
from pydantic import JsonValue
from torch import Tensor

from swarmops.contracts.config import Component
from swarmops.contracts.control import ObservationSpec
from swarmops.contracts.grid import Action
from swarmops.learning.learners import LEARNERS
from swarmops.learning.policy import NetworkPolicy
from swarmops.learning.types import Inputs, Learner, Shape

EXAMPLES: dict[str, dict[str, JsonValue]] = {}  # options of a learner that cannot be built without them
SMALL: dict[str, JsonValue] = {"hidden": 16, "epochs": 2, "minibatches": 2}  # and quick, for those that have them
SITUATIONS: dict[str, tuple[ObservationSpec, dict[str, JsonValue]]] = {
    "local": (ObservationSpec(level=1), {}),
    "goal": (ObservationSpec(level=2), {}),
    "memory": (ObservationSpec(level=2), {"memory": 8}),
    "messages": (ObservationSpec(level=3), {"memory": 8}),
    "each its own weights": (ObservationSpec(level=2), {"sharing": "none"}),
}
SEEDS, STEPS, ENVS, ROBOTS, CENTRAL = (4, 5, 6), 6, 8, 3, 5

every_learner = pytest.mark.parametrize("name", LEARNERS.names())
every_situation = pytest.mark.parametrize("situation", SITUATIONS)


@pytest.fixture(autouse=True)
def _double_and_one_thread() -> Iterator[None]:
    before, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(before)
    torch.set_num_threads(threads)


def known(name: str, options: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Those that a learner has."""
    fields = type(LEARNERS.options(Component(name=name, options=EXAMPLES.get(name, {})))).model_fields
    return {option: value for option, value in options.items() if option in fields}


def build(name: str, situation: str, seeds: tuple[int, ...] = SEEDS, /, **options: JsonValue) -> Learner:
    spec, more = SITUATIONS[situation]
    chosen = known(name, SMALL) | EXAMPLES.get(name, {}) | more | options
    factory = LEARNERS.build(Component(name=name, options=chosen))
    return factory(Shape(seeds=seeds, spec=spec, central=CENTRAL, robots=ROBOTS), torch.device("cpu"))


def watch(situation: str, robots: int = ROBOTS, *, envs: int = ENVS, seed: int = 0) -> Inputs:
    return scene(SITUATIONS[situation][0], len(SEEDS), STEPS + 1, envs, robots, central=CENTRAL, seed=seed)


def go_ahead(action: Tensor) -> Tensor:
    """Every robot is paid for moving, and the first one twice as much."""
    pay = (action == Action.FORWARD).double()
    pay[..., 0] *= 2
    return pay


def train(learner: Learner, seen: Inputs, updates: int = 3) -> Mapping[str, Tensor]:
    figures: Mapping[str, Tensor] = {}
    for update in range(updates):
        figures = learner.learn(play(learner, seen, go_ahead, progress=update / updates))
    return figures


def difference(some: Mapping[str, Tensor], other: Mapping[str, Tensor]) -> float:
    assert some.keys() == other.keys()
    return max(float((some[name] - other[name]).abs().max()) for name in some)


@every_learner
@every_situation
def test_a_decision_has_what_the_loop_expects_and_no_useless_action(name: str, situation: str) -> None:
    learner, seen = build(name, situation), watch(situation, envs=200)
    now, memory = seen.map(lambda field: field[:, 0]), learner.initial_memory(200, ROBOTS)
    assert not memory.any()
    for progress in (0.0, 0.3, 1.0):
        decision = learner.act(now, memory, progress)
        assert decision.action.dtype == torch.uint8
        assert decision.action.shape == (len(SEEDS), 200, ROBOTS)
        assert ((now.allowed >> decision.action & 1 == 1) | (decision.action == Action.WAIT)).all()
        assert set(plain(decision.action.flatten())) == set(Action)
        assert decision.memory.shape == memory.shape
        assert (decision.log_prob is not None) == learner.on_policy
        memory = decision.memory


@every_learner
@every_situation
def test_every_seed_learns_and_tells_how_it_goes(name: str, situation: str) -> None:
    learner = build(name, situation)
    before = [learner.actor(run) for run in range(len(SEEDS))]
    figures = train(learner, watch(situation))
    assert figures
    for figure in figures.values():
        assert figure.shape == (len(SEEDS),)
        assert figure.isfinite().all()
        assert not figure.requires_grad
    for run, old in enumerate(before):
        assert difference(old, learner.actor(run)) > 0


@every_learner
@every_situation
def test_it_learns_to_do_what_pays(name: str, situation: str) -> None:
    learner, updates = build(name, situation, learning_rate=0.01, discount=0.0), 40
    for update in range(updates):
        learner.learn(play(learner, watch(situation, envs=32, seed=update), go_ahead, progress=update / updates))
    never_seen = observed(watch(situation, envs=200, seed=updates).map(lambda field: field[0, 0]))
    for run in range(len(SEEDS)):
        policy = NetworkPolicy(learner.network(run), learner.actor(run))
        policy.reset(200, ROBOTS)
        moves = score(policy, never_seen).argmax(axis=-1) == Action.FORWARD
        assert moves[useful(never_seen)[..., Action.FORWARD]].mean() > 0.95


@every_learner
@every_situation
def test_three_seeds_together_learn_what_each_one_learns_alone(name: str, situation: str) -> None:
    together, seen = build(name, situation), watch(situation)
    train(together, seen)
    for run, seed in enumerate(SEEDS):
        alone = build(name, situation, (seed,))
        train(alone, seen.map(lambda field, run=run: field[run : run + 1]))
        assert difference(together.actor(run), alone.actor(0)) < 1e-6


@every_learner
@every_situation
def test_a_seed_does_not_notice_that_another_one_breaks(name: str, situation: str) -> None:
    learners = [build(name, situation), build(name, situation)]
    for learner, pay in zip(learners, (1.0, float("nan")), strict=True):
        for _ in range(3):
            data = play(learner, watch(situation), go_ahead)
            data.reward[1] *= pay
            learner.learn(data)
    fine, broken = learners
    assert [difference(fine.actor(run), broken.actor(run)) for run in (0, 2)] == [0, 0]
    assert any(weight.isnan().any() for weight in broken.actor(1).values())


LISTS: Mapping[str, list[JsonValue]] = {
    "learning_rate": [1e-3, 1e-2, 1e-4],
    "entropy": [0.0, 0.1, 1.0],
    "exploration": [0.0, 0.5, 0.05],
    "exploration_decay": [0.1, 0.9, 0.5],
}


@every_learner
def test_every_seed_may_have_its_own_settings(name: str) -> None:
    lists = {option: values for option, values in LISTS.items() if known(name, {option: None})}
    together, seen = build(name, "goal", **lists), watch("goal")
    train(together, seen)
    for run, seed in enumerate(SEEDS):
        alone = build(name, "goal", (seed,), **{option: values[run] for option, values in lists.items()})
        train(alone, seen.map(lambda field, run=run: field[run : run + 1]))
        assert difference(together.actor(run), alone.actor(0)) < 1e-6
    for option, values in lists.items():
        with pytest.raises(ValueError, match=f"`{option}` has 2 values and there are 3 seeds"):
            build(name, "goal", **{option: values[:2]})


# Each option with a value that is not the usual one, in the situation where it does something.
OTHERS: dict[str, tuple[str, JsonValue]] = {
    "learning_rate": ("goal", 1e-2),
    "discount": ("goal", 0.5),
    "hidden": ("goal", 8),
    "memory": ("goal", 4),
    "span": ("memory", 2),
    "sharing": ("goal", "none"),
    "messages": ("messages", "written"),
    "entropy": ("goal", 0.5),
    "clip": ("goal", 0.001),
    "gae_lambda": ("goal", 0.0),
    "epochs": ("goal", 1),
    "minibatches": ("goal", 1),
    "value_weight": ("goal", 5.0),
    "max_gradient": ("goal", 1e-3),
    "exploration": ("goal", 0.9),
    "exploration_decay": ("goal", 0.1),
    "target_rate": ("goal", 0.5),
}


@every_learner
def test_no_option_is_there_for_nothing(name: str) -> None:
    options = type(LEARNERS.options(Component(name=name, options=EXAMPLES.get(name, {})))).model_fields
    assert options.keys() <= OTHERS.keys(), "say in `OTHERS` where the new option does something"
    for option in options:
        situation, value = OTHERS[option]
        usual, other = build(name, situation), build(name, situation, **{option: value})
        for learner in (usual, other):
            train(learner, watch(situation))
        some, more = usual.actor(0), other.actor(0)
        same = some.keys() == more.keys() and all(torch.equal(weight, more[part]) for part, weight in some.items())
        assert not same, f"`{option}` changes nothing"


@every_learner
@every_situation
def test_one_that_was_stopped_goes_on_as_if_nothing_had_happened(name: str, situation: str, tmp_path: Path) -> None:
    whole, seen = build(name, situation), watch(situation)
    train(whole, seen)
    torch.save(whole.state_dict(), tmp_path / "resume.pt")
    again = build(name, situation)
    again.load_state_dict(torch.load(tmp_path / "resume.pt", weights_only=True))
    for learner in (whole, again):
        train(learner, seen)
    assert [difference(whole.actor(run), again.actor(run)) for run in range(len(SEEDS))] == [0, 0, 0]


@every_learner
def test_the_state_of_another_learner_is_refused(name: str) -> None:
    learner = build(name, "goal")
    with pytest.raises(ValueError, match="this learner saves"):
        learner.load_state_dict({"weights": torch.zeros(3)})


@every_learner
@pytest.mark.parametrize("situation", ["goal", "memory", "messages"])
def test_the_same_weights_work_with_any_number_of_robots(name: str, situation: str) -> None:
    learner = build(name, situation)
    for robots in (1, 2, 7):
        figures = train(learner, watch(situation, robots), updates=1)
        assert all(figure.isfinite().all() for figure in figures.values())


@every_learner
def test_weights_that_are_not_shared_need_their_robots(name: str) -> None:
    with pytest.raises(ValueError, match="3 robots, one by one, and there are 4"):
        build(name, "each its own weights").initial_memory(ENVS, ROBOTS + 1)


@every_learner
def test_only_those_that_say_so_read_the_whole_warehouse(name: str) -> None:
    learner, seen = build(name, "goal"), watch("goal")
    seen.central = None
    data = play(learner, seen, go_ahead)
    if learner.central:
        with pytest.raises(ValueError, match="central"):
            learner.learn(data)
    else:
        learner.learn(data)


@every_learner
def test_messages_are_only_for_level_3(name: str) -> None:
    build(name, "messages", messages="written")
    with pytest.raises(ValueError, match="`messages` is for the robots of level 3, and these are of level 2"):
        build(name, "goal", messages="written")


@every_learner
@every_situation
def test_what_it_learns_can_play(name: str, situation: str) -> None:
    learner, seen = build(name, situation), watch(situation)
    train(learner, seen)
    for run in range(len(SEEDS)):
        policy = NetworkPolicy(learner.network(run), learner.actor(run))
        assert policy.spec == SITUATIONS[situation][0]
        policy.reset(ENVS, ROBOTS)
        observation = observed(seen.map(lambda field, run=run: field[run, 0]))
        scores = score(policy, observation)
        assert (np.isfinite(scores) == useful(observation)).all()
        np.testing.assert_allclose(np.exp(scores).sum(axis=-1), 1, atol=1e-6)
