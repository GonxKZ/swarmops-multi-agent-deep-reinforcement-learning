"""Break the code in one place at a time, and see whether the tests of the package notice. mutants.py <shard> <shards>"""
import subprocess
import sys
import time
from pathlib import Path

G, C, K, A, M, V, P = (Path("src/swarmops") / f"{name}.py" for name in (
    "maps/generator", "maps/checks", "maps/catalogue", "maps/audit", "cli/commands/maps", "views/vector", "views/parallel"))
MUTANTS = [
    (G, "columns: Annotated[int, Field(ge=2, le=7)]", "columns: Annotated[int, Field(ge=2, le=8)]"),
    (G, "Field(min_length=1, max_length=4)]  # top first", "Field(min_length=1, max_length=5)]  # top first"),
    (G, "stations: Annotated[int, Field(ge=2, le=4)] = 2", "stations: Annotated[int, Field(ge=1, le=4)] = 2"),
    (G, "(-1, 0) if self.two_sided else (-1,)", "(0, -1) if self.two_sided else (-1,)"),
    (C, " | aisle[1:-1, :-2] | aisle[1:-1, 2:]", " | aisle[1:-1, :-2]"),
    (K, "if not (0 <= first < first + envs <= total):", "if not (first < first + envs <= total):"),
    (K, "if not (0 <= first < first + envs <= total):", "if not (0 <= first < first + envs <= total + 1):"),
    (K, "suite.first_env + first, suite.seed, suite.demand_seed, threads", "suite.first_env + first, suite.demand_seed, suite.seed, threads"),
    (K, '.decode(errors="replace")', ".decode()"),
    (K, 'return ", ".join(run[0] if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs)', 'return ", ".join(name for run in runs for name in run)'),
    (A, 'if suite.split in {"train", "validation", "test"}:', 'if suite.split in {"train", "validation"}:'),
    (A, '    yield from _misnamed("plan", written)\n', ""),
    (A, "max(one.first_env, other.first_env)", "min(one.first_env, other.first_env)"),
    (A, "    if not plans:\n        return  # without them there is nothing to say about the suites\n", ""),
    (A, '"calibration": range(2_000_000, 3_000_000),', '"calibration": range(2_000_000, 4_000_000),'),
    (A, '            yield f"{name!r} is not one of the plans that can be read"\n', ""),
    (A, "Batch(len(numbers), suite.first_env, suite.seed, suite.demand_seed)", "Batch(1, 0, 0, 0)"),
    (V, '"window": (0, 2 * Cell.UNSEEN - 1)', '"window": (0, Cell.UNSEEN - 1)'),
    (V, "max(box.height, box.width) - 1", "min(box.height, box.width) - 1"),
    (V, '"route": (-128, 127)', '"route": (0, 127)'),
    (V, "        self.simulator.reset(self._step, mask)\n        self._dispatcher.reset(self.simulator, mask)\n",
        "        self._dispatcher.reset(self.simulator, mask)\n        self.simulator.reset(self._step, mask)\n"),
    (P, "energy, np.iinfo(np.uint16).max)", "energy, 0)"),
    (P, "*(*place, rules.episode_steps) * shelves", "*(*place, 1) * shelves"),
    (M, 'sep="\\n", end="\\n" if found else "", file=sys.stderr)', 'sep="\\n", end="\\n" if found else "")'),
]
shard, shards = int(sys.argv[1]), int(sys.argv[2])
survivors = []
for number, (path, old, new) in enumerate(MUTANTS):
    if number % shards != shard:
        continue
    text = path.read_text()
    if text.count(old) != 1:
        print(f"{number:>3} CANNOT ({text.count(old)} times) {path.name}: {old[:70]!r}", flush=True)
        survivors.append(number)
        continue
    start = time.monotonic()
    try:
        path.write_text(text.replace(old, new))
        run = subprocess.run(["uv", "run", "--no-sync", "pytest", "-q", "-x", "-n", "4", "-p", "no:cacheprovider", "tests/maps", "tests/views"],
                             capture_output=True, text=True, timeout=400, check=False)
    finally:
        path.write_text(text)
    failed = [line for line in run.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    caught = run.returncode == 1 and bool(failed)
    if not caught:
        survivors.append(number)
    print(f"{number:>3} {'caught  ' if caught else 'SURVIVES'} {path.name}: {new.strip()[:70]!r} | "
          f"{(failed or run.stdout.splitlines()[-1:] or run.stderr.splitlines()[-1:])[0][:150]} [{time.monotonic() - start:.0f} s]", flush=True)
print("survivors", survivors)
