"""Throwaway: does what a robot remembers make tiny differences grow, and does rounding it stop them?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import numpy as np
import torch
from learning.scenes import observed, scene, score
from learning.test_policy import GOAL, MESSAGES, weights

from swarmops.learning import policy as module
from swarmops.learning.policy import NetworkPolicy
from swarmops.learning.types import Network

STEPS = 120
rounded = module._rounded


def play(network, size, threads, scale):
    random = torch.Generator().manual_seed(0)
    exact = {name: torch.randint(-512, 513, w.shape, generator=random) / 1024 * scale for name, w in weights(network).items()}
    parts = []
    torch.set_num_threads(threads)
    for first in range(0, 20, size):
        policy = NetworkPolicy(network, exact)
        policy.reset(min(size, 20 - first), 12)
        parts.append(np.stack([score(policy, observed(scene(network.spec, 20, 12, seed=t).map(lambda f, first=first: f[first : first + size]))) for t in range(STEPS)]))
    torch.set_num_threads(1)
    return np.concatenate(parts, axis=1)


print(torch.backends.cpu.get_cpu_capability())
for name, network in {"memory": Network(spec=GOAL, memory=128), "messages and memory": Network(spec=MESSAGES, memory=128, messages="learned")}.items():
    for scale in (0.25, 1.0):
        for label, function in (("all rounded", rounded), ("only the scores", None)):
            calls = [0]

            def only_scores(numbers):
                calls[0] += 1
                return rounded(numbers) if numbers.shape[-1] == 5 else numbers

            module._rounded = function or only_scores
            whole = play(network, 20, 1, scale)
            for size, threads in ((20, 4), (1, 1), (7, 2)):
                differ = (play(network, size, threads, scale) != whole).reshape(STEPS, -1).mean(axis=1)
                bad = np.flatnonzero(differ)
                print(f"{name}, weights x{scale}, {label}, batch {size}, {threads} threads: {'same' if not len(bad) else f'differs from step {bad[0]}, {differ[-10:].mean():.1%} of the last ones'}", flush=True)
