"""Throwaway: what a decision costs in 32 and in 64 bits, and how often a 32-bit draw is exactly zero."""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import torch
from learning.scenes import scene
from learning.test_policy import GOAL, MESSAGES

from swarmops.learning.actor import Actor
from swarmops.learning.types import Network

NETWORKS = {
    "no memory": Network(spec=GOAL),
    "memory of 128": Network(spec=GOAL, memory=128),
    "learned messages": Network(spec=MESSAGES, messages="learned"),
}
for threads in (1, 4):
    torch.set_num_threads(threads)
    for name, network in NETWORKS.items():
        seen, took = scene(network.spec, 1, 320, 12), {}
        for kind in (torch.float32, torch.float64):
            actor = Actor(network, runs=1).to(kind)
            kept = torch.zeros(1, 320, 12, actor.keeps, dtype=kind)
            times = []
            with torch.no_grad():
                for _ in range(60):
                    start = time.perf_counter()
                    actor.step(seen, kept)
                    times.append(time.perf_counter() - start)
            took[kind] = statistics.median(times[10:]) * 1000
        print(f"{threads} threads, {name}: {took[torch.float32]:.1f} ms in 32 bits and {took[torch.float64]:.1f} ms in 64, for 3840 robots", flush=True)
random, zeros, count = torch.Generator().manual_seed(0), 0, 0
for _ in range(64):
    zeros += int((torch.rand(2**24, generator=random) == 0).sum())
    count += 2**24
print(f"{zeros} exact zeros in {count} draws of 32 bits")
