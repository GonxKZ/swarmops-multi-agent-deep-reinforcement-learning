"""What only the methods that estimate values do: explore, aim with a slower network, and share the pay of a team."""

import copy
from collections.abc import Mapping

import pytest
import torch
from learning.scenes import plain, play, scene
from pydantic import JsonValue
from torch import Tensor

from swarmops.contracts.config import Component
from swarmops.contracts.control import ObservationSpec
from swarmops.learning.learners import LEARNERS
from swarmops.learning.types import Learner, Shape

GOAL = ObservationSpec(level=2)
every_method = pytest.mark.parametrize("name", ["idqn", "vdn", "qmix"])


def build(name: str, *, seeds: int = 2, **options: JsonValue) -> Learner:
    factory = LEARNERS.build(Component(name=name, options={"hidden": 16, **options}))
    return factory(Shape(seeds=tuple(range(seeds)), spec=GOAL, central=0, robots=2), torch.device("cpu"))


@every_method
def test_before_learning_nothing_is_worth_much(name: str) -> None:
    """The largest mistake is the one that is chosen, and with a discount of 0.99 it takes thousands of updates to fade.
    Nobody is paid here, so the loss is what the first values are wrong by."""
    learner = build(name)
    assert learner.learn(play(learner, scene(GOAL, 2, 3, 100, 2), torch.zeros_like))["loss"].max() < 1e-3


@every_method
def test_exploration_falls_from_trying_everything_to_its_last_share(name: str) -> None:
    learner = build(name, exploration=[0.1, 0.4], exploration_decay=[0.5, 1.0])
    state = learner.state_dict()
    for part in ("learned", "slow"):  # in every state, the best action is the last one
        state[part]["0.body.last.weight"].zero_()
        state[part]["0.body.last.bias"][:] = torch.arange(5.0)
    learner.load_state_dict(state)
    seen = scene(GOAL, 2, 4000, 2)
    seen.allowed.fill_(0b11111)
    for progress, expected in ((0.0, [0.2, 0.2]), (0.25, [0.45, 0.2]), (0.5, [0.9, 0.3]), (1.0, [0.9, 0.6])):
        action = learner.act(seen, learner.initial_memory(4000, 2), progress).action
        found = (action == 4).float().flatten(1).mean(dim=1)
        # From 1 down to its last share in a straight line: 0.55 of the times something else at a quarter, and so on.
        assert plain(found) == pytest.approx(expected, abs=0.03), progress


@pytest.mark.parametrize(("name", "following"), [("idqn", 40.0), ("vdn", 80.0)])
def test_the_learned_network_chooses_and_the_slow_one_values(name: str, following: float) -> None:
    learner = build(name, discount=0.5)
    state = learner.state_dict()
    for part, values in (("learned", [0.0, 1.0, 2.0, 4.0, 3.0]), ("slow", [90.0, 10.0, 20.0, 40.0, 50.0])):
        state[part]["0.body.last.weight"].zero_()
        state[part]["0.body.last.bias"][:] = torch.tensor(values)
    learner.load_state_dict(state)
    seen = scene(GOAL, 2, 3, 4, 2)
    seen.allowed.fill_(0b11111)
    # Each robot is paid 1 and 3. Nobody knows better than 3, which the slow network values at 40; the team has two.
    data = play(learner, seen, lambda action: torch.tensor([1.0, 3.0]).expand(action.shape))
    assert plain(learner.learn(data)["target"]) == pytest.approx([2 + 0.5 * following] * 2)


@every_method
def test_the_slow_network_goes_after_the_learned_one(name: str) -> None:
    learner = build(name, target_rate=0.25)
    before = copy.deepcopy(learner.state_dict())
    learner.learn(play(learner, scene(GOAL, 2, 3, 8, 2), lambda action: torch.ones(action.shape)))
    after = learner.state_dict()
    for part, slow in after["slow"].items():
        assert not torch.equal(after["learned"][part], before["learned"][part])
        torch.testing.assert_close(slow, 0.75 * before["slow"][part] + 0.25 * after["learned"][part])


def pay_one_and_three(learner: Learner) -> Mapping[str, Tensor]:
    """Two robots that always see the same are paid 1 and 3, whatever they do."""
    seen = scene(GOAL, 2, 1, 1, 1).map(lambda field: field.expand(-1, 3, 8, 2, *field.shape[4:]))
    figures: Mapping[str, Tensor] = {}
    for _ in range(300):
        figures = learner.learn(play(learner, seen, lambda action: torch.tensor([1.0, 3.0]).expand(action.shape)))
    return figures


@pytest.mark.parametrize("name", ["vdn", "qmix"])
def test_a_team_learns_the_mean_of_what_its_robots_are_paid(name: str) -> None:
    figures = pay_one_and_three(build(name, discount=0.0, learning_rate=0.01))
    assert plain(figures["value"]) == pytest.approx([2, 2], abs=0.05)
    assert figures["loss"].max() < 0.01


def test_robots_on_their_own_learn_what_each_one_is_paid() -> None:
    """Two that look alike and are paid 1 and 3 can only expect the mean, and are always wrong by one."""
    figures = pay_one_and_three(build("idqn", discount=0.0, learning_rate=0.01))
    assert plain(figures["value"]) == pytest.approx([2, 2], abs=0.05)
    assert plain(figures["loss"]) == pytest.approx([1, 1], abs=0.05)
