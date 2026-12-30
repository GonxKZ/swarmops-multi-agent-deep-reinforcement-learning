"""Measures a controller in every scenario of a suite."""

import argparse
import os
import time
import tomllib
from pathlib import Path
from typing import Final

from swarmops import dispatchers, simulators
from swarmops.cli.command import component
from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeRow, Players
from swarmops.evaluation import hypotheses
from swarmops.evaluation.match import Match
from swarmops.evaluation.rows import ENVIRONMENT, EPISODES, Evaluation, write
from swarmops.maps.catalogue import load_suite
from swarmops.provenance import describe

HELP = "play every scenario of a suite, measure it and write it down"

_DEFAULTS: Final = {"simulator": simulators.DEFAULT, "dispatcher": dispatchers.DEFAULT}


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", required=True, metavar="NAME", help="one of those that the package brings")
    for role in Players.model_fields:
        parser.add_argument(
            f"--{role}",
            type=component,
            metavar="NAME[:OPTION=VALUE,...]",
            help="one of those that `swarmops components` lists"
            + (f" ({_DEFAULTS[role]})" if role in _DEFAULTS else ""),
        )
    parser.add_argument("--players", type=Path, metavar="FILE", help="a TOML file with the three of them")
    parser.add_argument(
        "--batch", type=int, metavar="N", help="warehouses that play at once (all); with 1, decisions are timed too"
    )
    parser.add_argument("--threads", type=int, default=1, metavar="N", help="of the simulator (1)")
    parser.add_argument(
        "--final", action="store_true", help="open a test suite, once everything has been decided without it"
    )
    parser.add_argument(
        "--output", type=Path, metavar="FOLDER", help="for the result ($SWARMOPS_RUNS/evaluations/SUITE/CONTROLLER)"
    )
    parser.epilog = "Neither --batch nor --threads changes what is measured, other than the times."


def run(arguments: argparse.Namespace) -> int:
    suite = load_suite(arguments.suite)
    match = Match(suite, _players(arguments), batch=arguments.batch, threads=arguments.threads, final=arguments.final)
    written = hypotheses.commit() if suite.split == "test" else None
    runs = Path(os.environ.get("SWARMOPS_RUNS", "runs"), "evaluations")
    folder: Path = arguments.output or runs / suite.name / match.players.controller.name
    _prepare(folder, match)
    here, start = describe(), time.perf_counter()  # the code may change before the match is over
    rows = match.play()
    result = Evaluation(
        **here.model_dump(),
        suite=suite,
        players=match.players,
        weights=match.weights,
        hypotheses=written,
        rules_version=match.rules_version,
        batch=match.batch,
        threads=match.threads,
        seconds=time.perf_counter() - start,
    )
    write(folder / EPISODES, rows)
    (folder / ENVIRONMENT).write_text(f"{result.model_dump_json(indent=2)}\n", encoding="utf-8")
    rules = suite.rules
    print(f"suite {suite.name}: {len(rows)} scenarios, {rules.robots} robots, {rules.episode_steps} steps")
    print(", ".join(f"{role} {player.name}" for role, player in match.players))
    _show(rows)
    print(f"played in {result.seconds:.1f} s; the rows are in {folder}")
    return 0


def _players(arguments: argparse.Namespace) -> Players:
    chosen: dict[str, Component] = {
        role: getattr(arguments, role) for role in Players.model_fields if getattr(arguments, role)
    }
    file: Path | None = arguments.players
    if file is None:
        if "controller" not in chosen:
            raise ValueError("somebody has to move the robots: name it with --controller, or with --players")
        return Players.model_validate({role: Component(name=name) for role, name in _DEFAULTS.items()} | chosen)
    if chosen:
        raise ValueError(f"--players names the three of them, and there is --{' and --'.join(chosen)} too")
    try:
        return Players.model_validate(tomllib.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        raise ValueError(f"{file}: {error}") from error


def _prepare(folder: Path, match: Match) -> None:
    """Now, and not after playing for an hour. Only the result of the same match is written over."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not any((folder / name).exists() for name in (EPISODES, ENVIRONMENT)):
            return
        before = Evaluation.model_validate_json((folder / ENVIRONMENT).read_bytes())
    except (OSError, ValueError) as error:
        raise ValueError(f"{folder}: nothing can be written there: {error}") from error
    if (before.suite, before.players, before.weights) != (match.suite, match.players, match.weights):
        raise ValueError(f"{folder}: there is the result of another match; choose another folder with --output")


def _show(rows: list[EpisodeRow]) -> None:
    print(f"  {'':<20}{'mean':>12}{'least':>12}{'most':>12}")
    for name in dict.fromkeys(key for row in rows for key in row.metrics):
        values = [row.metrics[name] for row in rows if name in row.metrics]
        some = f"  in {len(values)} of {len(rows)}" if len(values) < len(rows) else ""
        mean = sum(values) / len(values)
        print(f"  {name:<20}{mean:>12.6g}{min(values):>12.6g}{max(values):>12.6g}{some}")
