"""Records an episode, checks that it comes out the same again, and puts it in a page together with the viewer."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from swarmops import dispatchers, simulators
from swarmops.cli.command import component
from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeRow, EpisodeTrace, Players
from swarmops.contracts.grid import Event
from swarmops.contracts.replay import Author
from swarmops.controllers import CONTROLLERS
from swarmops.evaluation.runner import play
from swarmops.maps.catalogue import load_suite, open_suite
from swarmops.registry import Registry
from swarmops.replay.bundle import bundle
from swarmops.replay.files import first_mistake, read, write
from swarmops.replay.pick import Pick, pick
from swarmops.replay.record import record
from swarmops.replay.verify import verify

HELP = "record an episode, play it again to check it, or make a page to look at it"
_DEFAULTS: Final = {
    "simulator": simulators.DEFAULT,
    "dispatcher": dispatchers.DEFAULT,
    "controller": "uncoordinated",
}


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", metavar="action", required=True)

    def add(name: str, act: Callable[[argparse.Namespace], int], text: str) -> argparse.ArgumentParser:
        child = actions.add_parser(name, help=text, description=text)
        child.set_defaults(act=act, refuse=child.error)
        return child

    child = add("record", _record, "play an episode and write it down")
    which = child.add_mutually_exclusive_group(required=True)
    which.add_argument("--suite", metavar="NAME", help="play a scenario of this suite")
    which.add_argument("--rows", type=Path, metavar="FILE", help="play an episode of this file of results again")
    child.add_argument(
        "--scenario", type=int, metavar="N", help="with --suite: which one, counting from 0; 0 if not said"
    )
    child.add_argument(
        "--pick",
        type=Pick,
        choices=list(Pick),
        metavar="|".join(Pick),
        help="with --rows: which one, by its deliveries; the median if nobody says anything",
    )
    for role, default in _DEFAULTS.items():
        child.add_argument(
            f"--{role}",
            type=component,
            metavar="NAME[:OPTION=VALUE,...]",
            help=f"one of those that `swarmops components` lists; if not said, {default}, or that of the row",
        )
    child.add_argument(
        "--final", action="store_true", help="open a test suite: nothing will be decided with the result"
    )
    child.add_argument("--output", type=Path, required=True, metavar="FILE", help="usually NAME.swarm.json.gz")

    child = add("verify", _verify, "play the actions of an episode again and say where it stops being the same")
    child.add_argument("episodes", type=Path, nargs="+", metavar="EPISODE")

    child = add("bundle", _bundle, "put the viewer and one or two episodes in one page that opens from the disk")
    child.add_argument("episode", type=Path, metavar="EPISODE")
    child.add_argument("other", type=Path, nargs="?", metavar="OTHER", help="played beside the first one, step by step")
    child.add_argument("--output", type=Path, required=True, metavar="PAGE", help="usually NAME.html")


def run(arguments: argparse.Namespace) -> int:
    return arguments.act(arguments)


def _record(arguments: argparse.Namespace) -> int:
    if arguments.scenario is not None and arguments.rows:
        arguments.refuse("argument --scenario: only with --suite")
    if arguments.pick and arguments.suite:
        arguments.refuse("argument --pick: only with --rows")
    which = arguments.pick or Pick.MEDIAN
    row = pick(arguments.rows, which) if arguments.rows else None
    suite = load_suite(row.scenario.suite if row else arguments.suite)
    if row and suite.rules.fingerprint() != row.rules_fingerprint:
        raise ValueError(f"suite {suite.name!r} has other rules now than when that row was written")
    place = row.scenario.env - suite.first_env if row else arguments.scenario or 0

    factory, one = _take(simulators.SIMULATORS, "simulator", arguments, row)
    dispatcher, two = _take(dispatchers.DISPATCHERS, "dispatcher", arguments, row)
    controller, three = _take(CONTROLLERS, "controller", arguments, row)
    if row and row.weights != controller.weights:
        raise ValueError(f"that episode was played with the weights {row.weights}, and these are {controller.weights}")
    simulator = open_suite(suite, factory, first=place, count=1, final=arguments.final)
    (trace,) = play(simulator, dispatcher, controller, suite)
    if row:
        _compare(trace, row)

    author = Author(
        players=Players(simulator=one, dispatcher=two, controller=three),
        level=controller.level,
        weights=controller.weights,
    )
    write(record(trace, author, simulator.rules_version), arguments.output)
    chosen = f", the {which} of {arguments.rows}" if row else ""
    print(f"{arguments.output}: {_deliveries(trace)} deliveries in {len(trace.actions)} steps, {_place(trace)}{chosen}")
    return 0


def _verify(arguments: argparse.Namespace) -> int:
    failed = False
    for path in arguments.episodes:
        try:
            difference = verify(replay := read(path))
        except ValueError as error:
            print(f"swarmops replay: {error}", file=sys.stderr)
            failed = True
            continue
        if difference:
            print(f"{path}: another episode since step {difference.step}: {difference.what}")
            failed = True
        else:
            print(f"{path}: the same episode, with the same {len(replay.recipe.digests)} digests")
    return int(failed)


def _bundle(arguments: argparse.Namespace) -> int:
    page = bundle([path for path in (arguments.episode, arguments.other) if path])
    try:
        arguments.output.write_text(page, encoding="utf-8")
    except OSError as error:
        raise ValueError(f"{arguments.output}: {error.strerror}") from error
    print(f"{arguments.output}: open it in a browser")
    return 0


def _take[T](
    registry: Registry[T], role: str, arguments: argparse.Namespace, row: EpisodeRow | None
) -> tuple[T, Component]:
    """Who plays, built, and as it is written down. With a row there is nothing to choose: it says who played."""
    said: Component | None = getattr(arguments, role)
    if row is None:
        chosen = said or Component(name=_DEFAULTS[role])
        return registry.build(chosen), registry.describe(chosen)
    played: Component = getattr(row.players, role)
    if said and registry.describe(said) != played:
        raise ValueError(f"that episode had another {role}: {played.model_dump_json()}")
    try:
        return registry.build(said or played), played
    except ValidationError as error:
        # What a row leaves out is where something was on the disk, such as the weights of a policy.
        raise ValueError(
            f"the row does not say enough about its {role}, use --{role}: {first_mistake(error)}"
        ) from error


def _compare(trace: EpisodeTrace, row: EpisodeRow) -> None:
    """The row is what was published. If the same scenario gives something else now, that has to be known."""
    if trace.scenario != row.scenario:
        raise ValueError(f"the scenario of that row has changed since it was written: {trace.scenario}")
    if _deliveries(trace) != row.metrics["deliveries"]:
        raise ValueError(
            f"that episode does not come out the same: it delivers {_deliveries(trace)} orders, and the row says"
            f" {row.metrics['deliveries']:g}"
        )


def _deliveries(trace: EpisodeTrace) -> int:
    return int((trace.events & Event.DELIVERED != 0).sum())


def _place(trace: EpisodeTrace) -> str:
    return f"map {trace.scenario.map}, warehouse {trace.scenario.env}"
