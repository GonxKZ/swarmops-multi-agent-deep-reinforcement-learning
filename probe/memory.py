"""What it takes to choose an episode out of a small file with many lines."""

import gzip
import resource
import sys
import time
from pathlib import Path

from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeRow, Players, Scenario
from swarmops.replay.pick import Pick, pick

path = Path("many.jsonl.gz")
if not path.exists():
    row = EpisodeRow(
        scenario=Scenario(suite="demo", split="demo", map="demo", map_fingerprint="0", seed=1, demand_seed=2, env=1, episode=0),
        players=Players(simulator=Component(name="a"), dispatcher=Component(name="b"), controller=Component(name="c")),
        rules_fingerprint="0",
        metrics={"deliveries": 1.0} | {f"m{k}": float(k) for k in range(20)},
    )
    with gzip.open(path, "wb", 9) as file:
        for _ in range(300):
            file.write((row.model_dump_json().encode() + b"\n") * 1000)
begin, before = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
pick(path, Pick.MEDIAN)
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
print(f"{path.stat().st_size} bytes, 300000 rows: from {before} MB to {after} MB, {time.perf_counter() - begin:.0f} s")
