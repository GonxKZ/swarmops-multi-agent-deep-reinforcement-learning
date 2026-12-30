"""What the package says that it does, done again."""

import gzip
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from swarmops.replay.files import unpack
from swarmops.replay.verify import verify

work = Path(tempfile.mkdtemp())
rng = random.Random(7)


def cli(*arguments):
    done = subprocess.run(["swarmops", "replay", *map(str, arguments)], capture_output=True, text=True)
    said = (done.stdout + done.stderr).replace(str(work), "").strip()
    print("$ replay", *(str(a).replace(str(work), "") for a in arguments), f"-> exit {done.returncode}\n    {said[:500]}")


def spoiled(name, data, act):
    whole = json.loads(gzip.decompress(data))
    act(whole)
    (work / name).write_bytes(gzip.compress(json.dumps(whole).encode()))
    return work / name


for simulator in ("reference", "ghost"):
    cli("record", "--suite", "demo", "--simulator", simulator, "--output", work / f"{simulator}.swarm.json.gz")
cli("verify", work / "reference.swarm.json.gz", work / "ghost.swarm.json.gz")
demo = (work / "reference.swarm.json.gz").read_bytes()
print("demo:", len(demo), "bytes")


def other_action(whole, robot=0, step=100):
    row = whole["recipe"]["actions"][robot]
    whole["recipe"]["actions"][robot] = row[:step] + str((int(row[step]) + 1) % 5) + row[step + 1 :]


cli("verify", spoiled("action.gz", demo, other_action))
cli("verify", spoiled("rules.gz", demo, lambda w: w["recipe"].update(rules_version=2)))
cli("verify", spoiled("version.gz", demo, lambda w: w.update(version=2)))
cli("verify", spoiled("cell.gz", demo, lambda w: w["columns"]["cell"][0].__setitem__(0, 5000)))
(work / "cut.gz").write_bytes(demo[: len(demo) // 2])
cli("verify", work / "cut.gz")
(work / "bomb.gz").write_bytes(gzip.compress(b" " * (200 << 20), 9))
print("bomb:", (work / "bomb.gz").stat().st_size, "bytes")
cli("verify", work / "bomb.gz")
cli("bundle", work / "bomb.gz", "--output", work / "page.html")
cli("bundle", work / "reference.swarm.json.gz", work / "ghost.swarm.json.gz", "--output", work / "page.html")

for path in sorted(Path("viewer/tests/episodes").glob("*.gz")):
    data = path.read_bytes()
    whole = json.loads(gzip.decompress(data))
    far = same = found = 0
    for _ in range(25):
        robot, step = rng.randrange(whole["robots"]), rng.randrange(whole["steps"])
        difference = verify(unpack(spoiled("x.gz", data, lambda w: other_action(w, robot, step)).read_bytes()))
        if difference is None:
            same += 1
        else:
            found += 1
            far = max(far, difference.step - step)
    print(f"{path.name}: {whole['robots']} robots, {whole['steps']} steps, {len(data)} bytes; 25 changed actions: "
          f"{found} found, at most {far} steps later; {same} change nothing")

data = Path("viewer/tests/episodes/eventful.swarm.json.gz").read_bytes()
outcomes = {}
for k in range(3000):
    if k < len(data):
        broken = data[:k]
    else:
        at = rng.randrange(len(data))
        broken = data[:at] + bytes([data[at] ^ (1 << rng.randrange(8))]) + data[at + 1 :]
    try:
        unpack(broken)
        said = "opened"
    except ValueError as error:
        said = str(error)[:60]
    except Exception as error:
        said = f"CRASH {error!r}"[:200]
    outcomes[said] = outcomes.get(said, 0) + 1
print("cut at each byte, and random bits changed:", outcomes)
