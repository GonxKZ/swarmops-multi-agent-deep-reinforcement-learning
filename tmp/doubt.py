"""Throwaway: how large are the digits in doubt of a policy before rounding, and how often would one cross a step?

doubt.py save <file>, and then doubt.py compare <file> <file>...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import torch
from learning.test_policy import SCORES
from learning.test_policy import played as play

from swarmops.learning import policy

usual, raw = policy._rounded, []


def keep(numbers):
    raw.append(numbers.clone())
    return usual(numbers)


policy._rounded = keep


def numbers(network, size, threads):
    """The scores and what is kept in each of the three steps, before rounding."""
    raw.clear()
    play(network, size=size, threads=threads)
    batches = [raw[first : first + 6] for first in range(0, len(raw), 6)]
    return [torch.cat([batch[place] for batch in batches], dim=1) for place in range(6)]


def compare(name, some, other):
    for what, places in (("scores", (0, 2, 4)), ("memory", (1, 3, 5))):
        a, b = (torch.cat([x[place].flatten() for place in places]) for x in (some, other))
        fine = a.isfinite()
        apart = (a[fine] - b[fine]).abs()
        if len(apart):
            print(f"{name}, {what}: {len(apart)} numbers, furthest {apart.max():.1e}, mean {apart.mean():.1e}, "
                  f"chance of crossing a step {apart.mean() / policy._STEP:.1e} per number, crossed {int((usual(a[fine]) != usual(b[fine])).sum())}", flush=True)


if sys.argv[1] == "save":
    print(torch.backends.cpu.get_cpu_capability())
    torch.save({name: numbers(network, 20, 1) for name, (network, _) in SCORES.items()}, sys.argv[2])
    for name, (network, _) in SCORES.items():
        whole = numbers(network, 20, 1)
        for size, threads in ((20, 4), (1, 1), (7, 2)):
            compare(f"{name}, batch {size} and {threads} threads", whole, numbers(network, size, threads))
else:
    first, *others = (torch.load(file) for file in sys.argv[2:])
    for file, other in zip(sys.argv[3:], others, strict=True):
        for name in SCORES:
            compare(f"{name}, {sys.argv[2]} and {file}", first[name], other[name])
