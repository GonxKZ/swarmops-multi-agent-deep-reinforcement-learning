"""Throwaway: train a learner in the 10 x 5 demo warehouse with the Python simulator, more or less as P09 will."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from swarmops import dispatchers, simulators
from swarmops.contracts.config import Component
from swarmops.contracts.control import Goals, ObservationSpec
from swarmops.contracts.grid import NONE
from swarmops.contracts.simulation import Batch, StepArrays
from swarmops.learning.learners import LEARNERS
from swarmops.learning.options import Channel
from swarmops.learning.policy import load_policy, save_policy
from swarmops.learning.types import Inputs, Sequences, Shape
from swarmops.maps.catalogue import load_map, load_suite
from swarmops.observer import Observer

name, level, seeds, envs, decisions = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
options = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
torch.set_num_threads(4)
GAINS = json.loads(os.environ.get("GAINS") or "{}")
if GAINS:  # other sizes of the first weights
    from swarmops.learning import q_learning
    from swarmops.learning.actor import Actor
    from swarmops.learning.mixers import Monotonic

    usual = q_learning.initialise

    def initialise(network, generators):
        if isinstance(network, Actor):
            places = {"hidden": [network.body.first, network.body.second], "last": [network.body.last]}
        else:
            assert isinstance(network, Monotonic)
            places = {"hidden": [network.first, network.offset[0]], "weights": [network.weights], "combine": [network.combine],
                      "shift": [network.shift], "offset": [network.offset[2]]}
        for place, layers in places.items():
            for layer in layers:
                layer.gain = GAINS.get(place, layer.gain)
        usual(network, generators)

    q_learning.initialise = initialise
suite, floor = load_suite("demo"), load_map("demo")
rules, spec = suite.rules, ObservationSpec(level=level)
ROBOTS, SCALE = rules.robots, 30.0


class World:
    def __init__(self, count, first, seed):
        self.sim = simulators.SIMULATORS.build(Component(name="reference"))(rules, Batch(count, first, seed, seed), [floor])
        self.dispatcher = dispatchers.DISPATCHERS.build(Component(name="nearest"))
        self.observer = Observer(self.sim, spec)
        self.step, self.goals = StepArrays.allocate(count, ROBOTS, rules.sensor_range), Goals.allocate(count, ROBOTS)
        self.sim.reset(self.step)
        self.dispatcher.reset(self.sim)
        self.seen = self.observer.attach(self.step)
        self.look()

    def look(self):
        self.dispatcher.assign(self.sim, self.goals)
        self.observer.complete(self.goals, self.seen)

    def potential(self):
        return -self.goals.remaining.astype(np.float32) / SCALE


def central(world):
    state, stride = world.sim.state, world.sim.layout.stride
    cells = state.cells.astype(np.int64)
    parts = [cells // stride / 16, cells % stride / 16, *(state.headings == k for k in range(4)), state.loads != NONE,
             *(world.goals.task == k for k in range(5)), world.goals.remaining / 64]
    return np.stack([part.astype(np.float32) for part in parts], axis=-1)


CENTRAL = 13


def tensors(world, runs):
    seen = world.seen

    def copied(values):
        t = torch.tensor(values)
        return t.view(runs, len(t) // runs, *t.shape[1:])

    return Inputs(copied(seen.window.view(np.int16)), copied(seen.allowed), copied(seen.body), copied(seen.marks),
                  None if seen.route is None else copied(seen.route),
                  None if seen.position is None else copied(seen.position), copied(central(world)))


def stack(items):
    fields = {n: getattr(items[0], n) for n in Inputs.__slots__}
    return Inputs(**{n: None if v is None else torch.stack([getattr(i, n) for i in items], dim=1) for n, v in fields.items()})


learner = LEARNERS.build(Component(name=name, options=options))(
    Shape(seeds=tuple(range(seeds)), spec=spec, central=CENTRAL, robots=ROBOTS), torch.device("cpu"))
world = World(seeds * envs, 0, 1)
memory = learner.initial_memory(envs, ROBOTS)
STEPS = 100 if learner.on_policy else 10
store, random = [], torch.Generator().manual_seed(0)
done, start, delivered, log = 0, time.time(), 0.0, []
while done < decisions:
    seen, chosen, before = [tensors(world, seeds)], [], memory
    rewards = []
    for t in range(STEPS):
        decision = learner.act(seen[-1], memory, done / decisions)
        memory, was = decision.memory, world.potential()
        world.sim.step(decision.action.view(-1, ROBOTS).numpy(), world.step)
        world.look()
        delivered += world.step.reward.sum()
        rewards.append(torch.tensor(world.step.reward + learner.discount * world.potential() - was).view(seeds, envs, ROBOTS))
        chosen.append(decision)
        seen.append(tensors(world, seeds))
        done += envs * ROBOTS
    cut = torch.zeros(seeds, STEPS, envs, dtype=torch.bool)
    cut[:, -1] = torch.tensor(world.step.truncated).view(seeds, envs)
    data = Sequences(stack(seen), torch.stack([d.action for d in chosen], 1),
                     torch.stack([d.log_prob for d in chosen], 1) if learner.on_policy else None,
                     torch.stack(rewards, 1), torch.zeros_like(cut), cut, before)
    if world.step.truncated.any():
        assert world.step.truncated.all()
        world.sim.reset(world.step)
        world.look()
        memory = learner.initial_memory(envs, ROBOTS)
    if learner.on_policy:
        figures = learner.learn(data)
    else:
        store = [*store[-199:], data]
        for _ in range(4):
            pick = torch.randint(0, len(store), (min(8, len(store)),), generator=random).tolist()
            some = [store[i] for i in pick]
            joined = Sequences(
                Inputs(**{n: None if getattr(some[0].inputs, n) is None else torch.cat([getattr(s.inputs, n) for s in some], 2) for n in Inputs.__slots__}),
                torch.cat([s.action for s in some], 2), None, torch.cat([s.reward for s in some], 2),
                torch.cat([s.ended for s in some], 2), torch.cat([s.cut for s in some], 2), torch.cat([s.memory for s in some], 1))
            figures = learner.learn(joined)
    if done % (envs * ROBOTS * 2000) < envs * ROBOTS * STEPS:
        shown = {k: [round(x, 3) for x in v.tolist()] for k, v in figures.items()}
        print(f"{done:>8} decisions per seed, {time.time() - start:5.0f} s, delivered per episode {delivered / (seeds * envs) * 500 / 2000:.2f}", shown, flush=True)
        delivered = 0.0

COUNT = 20


def evaluate(policy):
    test, generator = World(COUNT, 1000, 99), np.random.default_rng(0)
    policy.reset(COUNT, ROBOTS)
    out, total = np.zeros((COUNT, ROBOTS, 5), np.float32), 0.0
    for _ in range(rules.episode_steps):
        policy.score(test.seen, out)
        actions = (out + generator.gumbel(size=out.shape)).argmax(-1).astype(np.uint8)
        test.sim.step(actions, test.step)
        test.look()
        total += test.step.reward.sum()
    return total / COUNT


for run in range(seeds):
    folder = Path(__file__).parent / "models" / f"{name}-{level}-{run}"
    weights = save_policy(folder, learner.network(run), learner.actor(run), run="0" * 64, training_seed=run, decisions=done, commit="none")
    line = f"seed {run}: {evaluate(load_policy(folder)):.2f} deliveries per episode, {weights.sha256[:12]}"
    if level == 3:
        for channel in (Channel(content="silent"), Channel(content="shuffled"), Channel(lost=0.5)):
            line += f"; {channel.content}, lost {channel.lost}: {evaluate(load_policy(folder, channel)):.2f}"
    print(line, flush=True)


def growth(run):
    """Two robots' memories that begin a millionth of a millionth apart, and see and do the same: do they come together?"""
    policy, other = (load_policy(Path(__file__).parent / "models" / f"{name}-{level}-{run}") for _ in range(2))
    test, generator = World(COUNT, 1000, 99), np.random.default_rng(0)
    out, apart = np.zeros((COUNT, ROBOTS, 5), np.float32), []
    for each in (policy, other):
        each.reset(COUNT, ROBOTS)
    from swarmops.learning import policy as module

    module._rounded = lambda numbers: numbers
    for t in range(rules.episode_steps):
        if t in (10, 200):
            other._kept = policy._kept + 1e-12
        other.score(test.seen, out)
        policy.score(test.seen, out)
        apart.append(float((policy._kept - other._kept).abs().max()))
        actions = (out + generator.gumbel(size=out.shape)).argmax(-1).astype(np.uint8)
        test.sim.step(actions, test.step)
        test.look()
    print(f"seed {run}: memories 1e-12 apart at steps 10 and 200 are later apart by",
          {t: f"{apart[t]:.0e}" for t in (10, 20, 50, 100, 199, 200, 220, 300, 499)}, flush=True)


if learner.initial_memory(1, ROBOTS).shape[-1] and "memory" in options:
    for run in range(seeds):
        growth(run)
