"""What the program says when a file is wrong. It writes in the catalogue and puts it back."""
import subprocess
from pathlib import Path

FOLDER = Path("src/swarmops/maps")


def order(*words):
    run = subprocess.run(["uv", "run", "--no-sync", "swarmops", "maps", *words], capture_output=True, text=True, check=False)
    print("$ swarmops maps", *words, "->", run.returncode)
    print("\n".join(f"    {line}" for line in (run.stdout + run.stderr).splitlines()[-14:]))


def with_files(files, *orders):
    try:
        for path, text in files.items():
            (FOLDER / path).write_text(text)
        for words in orders:
            order(*words)
    finally:
        for path in files:
            (FOLDER / path).unlink()


good = (FOLDER / "suites/validation.toml").read_text()
print("== a suite with a wrong rule")
with_files({"suites/open-50.toml": good.replace("robots = 12", "robots = 0")}, ["show"], ["show", "open-50"], ["check"])
print("== an open loop with a pace, in the numbers that are kept for it")
open_loop = good.replace("first_env = 2_000_000", "first_env = 2_005_000").replace("open_orders = 12", "open_orders = 12\narrivals_per_step = 0.2")
with_files({"suites/open-50.toml": open_loop}, ["show"], ["show", "open-50"], ["check"])
print("== a plan with a wrong key")
with_files({"plans/yard.toml": "colums = 3\nheights = [2, 3]\n"}, ["show", "yard"], ["check"])
print("== a drawn plan with the blocks of a reserved group, in a validation suite")
with_files(
    {
        "plans/mine.toml": """rows = [
  ".............",
  ".XX.XX.XX.XX.",
  ".XX.XX.XX.XX.",
  ".............",
  ".XX.XX.XX.XX.",
  ".XX.XX.XX.XX.",
  ".............",
  ".....GG......",
]
""",
        "suites/mine.toml": 'split = "validation"\nmaps = ["mine"]\nfingerprints = ["0"]\nepisodes_per_map = 1\nfirst_env = 2_900_000\n[rules]\nrobots = 3\nopen_orders = 3\n',
    },
    ["show", "mine"], ["check"],
)
