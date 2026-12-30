"""Small games whose answer is known. Each algorithm plays them through the same door as a warehouse."""

from collections.abc import Mapping

import pytest
import torch
from learning.scenes import observed, plain, play, score
from pydantic import JsonValue
from torch import Tensor

from swarmops.contracts.config import Component
from swarmops.contracts.control import BODY, ObservationSpec
from swarmops.contracts.grid import HEADING_SHIFT, Action, Cell
from swarmops.learning.learners import LEARNERS
from swarmops.learning.policy import NetworkPolicy
from swarmops.learning.types import Inputs, Learner, Sequences, Shape

pytestmark = pytest.mark.slow

# Each game is tiny, and PPO needs no more than one part to go over it.
QUICK: Mapping[str, dict[str, JsonValue]] = {"ippo": {"minibatches": 1}, "mappo": {"minibatches": 1}}


def build(name: str, robots: int, /, *, seeds: int, **options: JsonValue) -> Learner:
    factory = LEARNERS.build(Component(name=name, options=QUICK.get(name, {}) | options))
    spec = ObservationSpec(level=1)
    return factory(Shape(seeds=tuple(range(seeds)), spec=spec, central=0, robots=robots), torch.device("cpu"))


def empty(*shape: int, allowed: tuple[Action, ...]) -> Inputs:
    """Robots in the middle of nowhere, each one with its own mark."""
    marks = torch.zeros(*shape, 3, 3, dtype=torch.uint8)
    marks[..., 1, 1] = torch.arange(1, shape[-1] + 1)
    return Inputs(
        window=torch.zeros(*shape, 3, 3, dtype=torch.int16),
        allowed=torch.full(shape, sum(1 << action for action in allowed), dtype=torch.uint8),
        body=torch.zeros(*shape, len(BODY), dtype=torch.uint8),
        marks=marks,
        route=None,
        position=None,
        central=None,
    )


def favourite(learner: Learner, run: int, inputs: Inputs) -> Tensor:
    """The most likely action of the policy that a seed has learned, for a scene [E, A, ...]."""
    policy, (envs, robots) = NetworkPolicy(learner.network(run), learner.actor(run)), inputs.allowed.shape
    policy.reset(envs, robots)
    return torch.tensor(score(policy, observed(inputs))).argmax(dim=-1)


# The two-step game of QMIX. What the first robot does decides the table, and then both choose a row and a column.
TABLES = torch.tensor([[[7.0, 7.0], [7.0, 7.0]], [[0.0, 1.0], [1.0, 8.0]]])


def at(state: Tensor) -> Inputs:
    """What both robots see in state 0, the first one, and in 1 and 2, the tables: the state itself."""
    inputs = empty(*state.shape, 2, allowed=(Action.WAIT, Action.FORWARD))
    inputs.body[..., BODY.index("heading")] = state.unsqueeze(-1).byte()
    return inputs


@pytest.mark.parametrize(("name", "pay"), [("idqn", 7), ("vdn", 7), ("qmix", 8)])
def test_only_a_mixture_finds_the_best_pay_of_the_two_step_game(name: str, pay: int) -> None:
    seeds, envs = 5, 32
    learner = build(name, 2, seeds=seeds, hidden=32, learning_rate=3e-3)
    random = torch.Generator().manual_seed(0)
    ended = torch.tensor([False, True]).view(1, 2, 1).expand(seeds, 2, envs)
    for _ in range(600):
        action = torch.randint(0, 2, (seeds, 2, envs, 2), generator=random)  # everything is tried equally often
        table = action[:, 0, :, 0]
        first, nothing = torch.zeros_like(table), torch.zeros(seeds, envs)
        earned = torch.stack([nothing, TABLES[table, action[:, 1, :, 0], action[:, 1, :, 1]]], dim=1)
        data = Sequences(
            inputs=at(torch.stack([first, table + 1, first], dim=1)),
            action=action.byte(),
            log_prob=None,
            reward=earned.unsqueeze(-1).expand(-1, -1, -1, 2),
            ended=ended,
            cut=torch.zeros_like(ended),
            memory=learner.initial_memory(envs, 2),
        )
        learner.learn(data)
    for run in range(seeds):
        table = favourite(learner, run, at(torch.tensor([0])))[0, 0]
        row, column = favourite(learner, run, at(table.view(1) + 1))[0]
        assert TABLES[table, row, column] == pay


def test_a_warehouse_that_always_pays_one_is_worth_a_hundred() -> None:
    """1 / (1 - 0.99) = 100, also when the clock stops an episode every 500 steps. The second seed takes those cuts for
    ends, to show what comes out when they are treated wrong: some 80."""
    seeds, steps, envs = 2, 100, 5
    learner = build("ippo", 1, seeds=seeds, hidden=32, learning_rate=3e-3)
    seen, right = empty(seeds, steps + 1, envs, 1, allowed=(Action.WAIT,)), torch.tensor([True, False]).view(2, 1, 1)
    figures: Mapping[str, Tensor] = {}
    for segment in range(60):
        over = torch.zeros(seeds, steps, envs, dtype=torch.bool)
        over[:, -1, segment % envs] = True
        data = play(learner, seen, lambda action: torch.ones(action.shape), ended=over & ~right, cut=over & right)
        figures = learner.learn(data)
    worth, wrong = plain(figures["value"])
    assert worth == pytest.approx(100, abs=2)
    assert 75 < wrong < 85


def face_to_face(seeds: int, envs: int, random: torch.Generator) -> Inputs:
    """Two robots with room for one between them, and with new marks. Each one sees that of the other."""
    inputs = empty(seeds, 2, envs, 2, allowed=(Action.WAIT, Action.FORWARD))
    marks = torch.stack([torch.randperm(255, generator=random)[:2] + 1 for _ in range(seeds * envs)])
    marks = marks.view(seeds, 1, envs, 2).byte()
    inputs.marks[..., 1, 1] = marks
    for robot, (heading, row) in enumerate(((0, 0), (2, 2))):  # one looks north, and the other one south
        inputs.body[..., robot, BODY.index("heading")] = heading
        inputs.window[..., robot, row, 1] = Cell.ROBOT + ((2 - heading) << HEADING_SHIFT)
        inputs.marks[..., robot, row, 1] = marks[..., 1 - robot]
    return inputs


def crossing(action: Tensor) -> Tensor:
    """What each robot is paid: 1 if one of them goes through, -0.5 if both try, and nothing if nobody does."""
    tries = (action == Action.FORWARD).long().sum(dim=-1, keepdim=True)
    return torch.tensor([0.0, 1.0, -0.5])[tries].expand(action.shape)


@pytest.mark.parametrize("name", ["ippo", "mappo", "idqn", "vdn", "qmix"])
def test_robots_that_can_tell_each_other_apart_learn_to_give_way(name: str) -> None:
    seeds, envs, updates, paid = 3, 64, 300, torch.zeros(3)
    learner = build(name, 2, seeds=seeds, hidden=32, learning_rate=3e-3)
    random = torch.Generator().manual_seed(0)
    once = torch.ones(seeds, 1, envs, dtype=torch.bool)
    never_seen = face_to_face(1, 200, random).map(lambda field: field[0, 0])
    for update in range(updates):
        learner.learn(play(learner, face_to_face(seeds, envs, random), crossing, ended=once, progress=update / updates))
        if update % 20 == 19:
            paid = torch.stack([crossing(favourite(learner, run, never_seen)).mean() for run in range(seeds)])
            if paid.min() > 0.95:
                break
    assert paid.min() > 0.95


@pytest.mark.parametrize(("name", "options"), [("ippo", {"entropy": 0.05}), ("idqn", {})])
def test_only_a_network_with_memory_remembers_a_signal(name: str, options: dict[str, JsonValue]) -> None:
    """Only in the first step does the robot see whether it is loaded. Three steps later it has to turn left if it was,
    and to move forward if not. What it does before that is not paid for: the discount is 0."""
    seeds, envs, steps, updates = 2, 64, 4, 200
    best = {0: torch.zeros(seeds), 32: torch.zeros(seeds)}  # hits, in the best twenty updates in a row of each seed
    for memory, hits in best.items():
        learner = build(name, 1, seeds=seeds, memory=memory, hidden=32, learning_rate=3e-3, discount=0.0, **options)
        random = torch.Generator().manual_seed(0)
        ended = torch.zeros(seeds, steps, envs, dtype=torch.bool)
        ended[:, -1] = True
        recent: list[Tensor] = []
        for update in range(updates):
            seen = empty(seeds, steps + 1, envs, 1, allowed=(Action.WAIT, Action.FORWARD, Action.LEFT))
            loaded = torch.randint(0, 2, (seeds, envs, 1), generator=random)
            seen.body[:, 0, ..., BODY.index("loaded")] = loaded.byte()
            data = play(learner, seen, torch.zeros_like, ended=ended, progress=update / updates)
            answer = torch.where(loaded == 1, Action.LEFT, Action.FORWARD)
            data.reward[:, -1] = (data.action[:, -1] == answer).float()
            learner.learn(data)
            recent = [*recent[-19:], data.reward[:, -1].flatten(1).mean(dim=1)]
            if len(recent) == 20:
                hits.copy_(torch.maximum(hits, torch.stack(recent).mean(dim=0)))
            if hits.min() > 0.9:
                break
    assert best[0].max() < 0.6  # it cannot do better than to always give the same answer, or a coin
    assert best[32].min() > 0.9
