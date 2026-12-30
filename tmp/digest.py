"""Throwaway: the digests of the scores, with every batch and number of threads, to write them in the test."""

import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import numpy as np
import torch
from learning.test_policy import SCORES
from learning.test_policy import played as play

torch.set_num_threads(1)
print(torch.backends.cpu.get_cpu_capability(), flush=True)
for name, (network, _) in SCORES.items():
    start = time.time()
    whole = play(network, size=20, threads=1)
    others = {}
    for size, threads in ((20, 4), (1, 1), (7, 2)):
        other = play(network, size=size, threads=threads)
        others[size, threads] = int((other != whole).sum())
    finite = whole[np.isfinite(whole)]
    print(name, hashlib.sha256(whole.astype("<f4").tobytes()).hexdigest()[:16], "different numbers:", others, "of", whole.size, f"from {finite.min():.1f} to {finite.max():.3f}, {time.time() - start:.0f} s", flush=True)
    if "write" in sys.argv:
        file = Path(__file__).resolve().parents[1] / "tests/learning/test_policy.py"
        file.write_text(file.read_text().replace('""),', f'"{hashlib.sha256(whole.astype("<f4").tobytes()).hexdigest()[:16]}"),', 1))
