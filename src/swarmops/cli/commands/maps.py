"""Floor plans, and the closed lists of scenarios that are played on them."""

import argparse
import sys
from collections import Counter
from collections.abc import Mapping
from typing import Any

from swarmops.contracts.evaluation import Suite
from swarmops.contracts.grid import Cell
from swarmops.maps import audit, catalogue, sets
from swarmops.maps.checks import check_plan
from swarmops.maps.generator import BlockPlan

HELP = "show the floor plans and the suites, check them, and draw them again"


def configure(parser: argparse.ArgumentParser) -> None:
    orders = parser.add_subparsers(dest="order", metavar="order", required=True)
    show = orders.add_parser("show", help="draw a plan or list those of a suite; without a name, list the suites")
    show.add_argument("name", nargs="?", metavar="PLAN|SUITE")
    orders.add_parser("check", help="draw the sets of plans again, compare them, and look for mistakes in every file")
    orders.add_parser("build", help="write the sets of plans and their suites, as swarmops/maps/sets.py says")


def run(arguments: argparse.Namespace) -> int:
    if arguments.order == "build":
        return _build()
    if arguments.order == "check":
        return _check()
    if arguments.name is None:
        return _list()
    return _show(arguments.name)


def _build() -> int:
    written, wanted = catalogue.texts(), sets.files()
    changed = {path: text for path, text in wanted.items() if written.get(path) != text}
    try:
        catalogue.write(changed)
    except OSError as error:
        raise ValueError(f"the catalogue cannot be written: {error}") from error
    print(*(f"wrote {path}" for path in changed), f"{len(wanted) - len(changed)} files were already right", sep="\n")
    return 0


def _check() -> int:
    found = list(audit.problems())
    print(*found, sep="\n", end="\n" if found else "", file=sys.stderr)
    if found:
        return 1
    print(f"{len(catalogue.names('plans'))} plans and {len(catalogue.names('suites'))} suites: all right")
    return 0


def _list() -> int:
    print(f"{'suite':<20}{'split':<12}{'plans':>6}{'robots':>8}{'orders':>8}{'scenarios':>11}{'from':>11}  seed")
    for suite in map(catalogue.load_suite, catalogue.names("suites")):
        rules, scenarios = suite.rules, suite.episodes_per_map * len(suite.maps)
        seeds = " and ".join(str(seed) for seed in dict.fromkeys((suite.seed, suite.demand_seed)))
        print(
            f"{suite.name:<20}{suite.split:<12}{len(suite.maps):>6}{rules.robots:>8}{rules.open_orders:>8}"
            f"{scenarios:>11,}{suite.first_env:>11,}  {seeds}"
        )
    return 0


def _show(name: str) -> int:
    is_suite, is_plan = name in catalogue.names("suites"), name in catalogue.names("plans")
    if not is_suite and not is_plan:
        raise ValueError(
            f"{name!r} is neither a suite nor a plan: `swarmops maps show` lists the suites, and with the name of one,"
            " its plans"
        )
    if is_suite:
        _show_suite(catalogue.load_suite(name))
    if is_plan:
        _show_plan(name)
    return 0


def _show_suite(suite: Suite) -> None:
    print(f"suite {suite.name}, of split {suite.split}: {suite.episodes_per_map} scenarios in each plan")
    rules = suite.rules.model_dump(exclude_defaults=True)
    if "energy" in rules:  # a table inside the other one
        rules["energy"] = f"({_listed(rules['energy'])})"
    print("rules:", _listed(rules))
    print(f"{'plan':<24}{'size':>7}{'aisle':>7}{'shelves':>9}  blocks")
    for name, plan in zip(suite.maps, catalogue.load_plans(suite.maps), strict=True):
        floor = plan.build(name)
        size, shelves = "{1}x{0}".format(*floor.flags.shape), int((floor.flags == Cell.STORAGE).sum())
        blocks = "{} x {}".format(*plan.group) if isinstance(plan, BlockPlan) else "drawn by hand"
        print(f"{name:<24}{size:>7}{floor.aisle_cells:>7}{shelves:>9}  {blocks}")


def _show_plan(name: str) -> None:
    (plan,) = catalogue.load_plans([name])
    floor = plan.build(name)
    height, width = floor.flags.shape
    counts = Counter(floor.flags.ravel().tolist())
    print(*floor.rows, sep="\n")
    print(
        f"plan {name}, {width} x {height}: {floor.aisle_cells} cells of aisle, {counts[Cell.STORAGE]} shelves,"
        f" {counts[Cell.STATION]} stations, {counts[Cell.CHARGER]} chargers, {counts[Cell.WALL]} walls"
    )
    print(_listed(plan.model_dump(exclude_defaults=True)) if isinstance(plan, BlockPlan) else "drawn by hand")
    print(f"fingerprint {floor.fingerprint}")
    check_plan(floor)


def _listed(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{key} {value}" for key, value in values.items())
