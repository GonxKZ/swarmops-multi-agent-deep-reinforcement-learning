import re
import subprocess
from pathlib import Path

SPOIL = [
    ("replay/verify.py", "if len(orders) != len(replay.orders):", "if False:"),
    ("replay/verify.py", '"energy": state.energy[0],', '"energy": said["energy"][:, t],'),
    ("replay/files.py", 'yield from _unsaid(value, f"{inside}{name}.")', "yield from ()"),
    ("replay/record.py", "np.minimum(trace.actions, 9)", "trace.actions"),
    ("replay/check.py", "if found.fingerprint != floor.sha256:", "if False:"),
    ("replay/bundle.py", 'escape(path.name.encode(errors="replace").decode())', "path.name"),
    ("cli/commands/replay.py", "if row and suite.rules.fingerprint() != row.rules_fingerprint:", "if False:"),
    ("cli/commands/replay.py", "if row and row.weights != controller.weights:", "if False:"),
    ("cli/commands/replay.py", "        _compare(trace, row)\n", "        pass\n"),
]
for name, old, new in SPOIL:
    path = Path("src/swarmops") / name
    whole = path.read_text()
    assert whole.count(old) == 1, (name, old, whole.count(old))
    path.write_text(whole.replace(old, new))
    done = subprocess.run(["pytest", "-q", "-n", "4", "tests/replay"], capture_output=True, text=True)
    who = re.findall(r"^(?:FAILED|ERROR) \S+::(\S+)", done.stdout, re.M)
    print("NOBODY NOTICES" if done.returncode == 0 else "noticed", f"(exit {done.returncode}):", name, old.strip()[:80], "\n   ", who[:3], flush=True)
    path.write_text(whole)
