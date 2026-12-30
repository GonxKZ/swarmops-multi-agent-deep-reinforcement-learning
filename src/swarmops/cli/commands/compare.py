"""Says how far apart several methods are, and how well that is known."""

import argparse
import math
from pathlib import Path
from string import ascii_uppercase
from typing import NamedTuple

from swarmops.evaluation.rows import EPISODES, read
from swarmops.evaluation.statistics.comparison import Comparison, Method, check, collect, compare
from swarmops.evaluation.statistics.estimates import mean

HELP = "compare two or more methods that have played the same scenarios"


class _Margin(NamedTuple):
    size: float
    share: bool


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("first", type=Path, metavar="FIRST", help="a folder of `swarmops evaluate`, or its rows")
    parser.add_argument("others", type=Path, nargs="+", metavar="OTHER", help="each one is compared with the first")
    parser.add_argument("--metric", default="deliveries", metavar="NAME", help="what is compared (deliveries)")
    parser.add_argument(
        "--margin",
        type=_margin,
        default="10%",
        metavar="NUMBER[%]",
        help="a smaller difference does not matter; with %%, it is a share of the mean of the first one (10%%)",
    )
    parser.add_argument("--margin-of", type=Path, metavar="OTHER", help="take that share from this one instead")


def run(arguments: argparse.Namespace) -> int:
    first, *others = [_method(path, arguments.metric) for path in (arguments.first, *arguments.others)]
    margin, note = _find_margin(arguments, first)
    found = compare(first, others, margin)

    letters = dict(zip(ascii_uppercase[: len(others) + 1], (first, *others), strict=True))
    maps, scenarios = len(set(first.maps)), len(first.scenarios)
    print(f"{arguments.metric} in {_count(scenarios, 'scenario')} of {first.scenarios[0].suite}, {_count(maps, 'map')}")
    for letter, method in letters.items():
        print(f"{letter}  {method.players.controller.name}, from {method.name}")
    print(f"\n{'mean':>14}{'sd':>12}   95 % interval")
    for letter, method in letters.items():
        _show_method(letter, method)
    for letter, one in zip(list(letters)[1:], found, strict=True):
        _show_comparison(letter, one, first, letters[letter], len(found))
        print(f"   answer: {one.answer}, with a margin of {margin:.6g}{note}")
    return 0


def _margin(text: str) -> _Margin:
    try:
        size = float(text.removesuffix("%"))
    except ValueError:
        size = math.nan
    if not 0 < size < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number, with or without %")
    return _Margin(size / 100, share=True) if text.endswith("%") else _Margin(size, share=False)


def _method(path: Path, metric: str) -> Method:
    return collect(str(path), read(path / EPISODES if path.is_dir() else path), metric)


def _find_margin(arguments: argparse.Namespace, first: Method) -> tuple[float, str]:
    margin: _Margin = arguments.margin
    if not margin.share:
        return margin.size, ""
    giver = first
    if arguments.margin_of:
        giver = _method(arguments.margin_of, arguments.metric)
        check(first, giver)
    average = giver.units.mean().item()
    if average <= 0:
        raise ValueError(f"{giver.name}: a share of {average:.6g} is no margin; give the number itself with --margin")
    return margin.size * average, f", {100 * margin.size:.6g} % of the mean of {'A' if giver is first else giver.name}"


def _show_method(letter: str, method: Method) -> None:
    units = method.units
    spread = f"{units.std(ddof=1):.6g}" if len(units) > 1 else "-"
    interval = _between(mean(units).interval())
    print(f"{letter}{units.mean():>13.6g}{spread:>12}   {interval}, {_count(len(units), method.unit)}")
    if method.seeds:
        print("   " + ", ".join(f"{seed}: {value:.6g}" for seed, value in zip(method.seeds, units, strict=True)))


def _show_comparison(letter: str, found: Comparison, first: Method, other: Method, comparisons: int) -> None:
    unit, level = other.unit if other.seeds else first.unit, 1 - found.alpha
    sure = f"({100 * level:.4g} %)"
    print(f"\n{letter} - A: {found.difference.value:.6g}")
    print(f"   with other {unit}s, {_between(found.difference.interval(level))} {sure}")
    if found.anywhere and unit != first.place:
        print(f"   and with other {first.place}s too, {_between(found.anywhere)} {sure}")
    if found.share is not None:
        reach = f", {_between(found.share_anywhere)} {sure}" if found.share_anywhere else ""
        print(f"   {letter} / A: {found.share:.6g}{reach}")
    corrected = f", {found.p:.4g} corrected for {comparisons} comparisons" if comparisons > 1 else ""
    exact = "" if found.permutation is None else f"; dealing the values out in every way, {found.permutation:.4g}"
    print(f"   p = {found.difference.p:.4g}{corrected}{exact}")


def _between(ends: tuple[float, float]) -> str:
    low, high = ends
    return f"from {low:.6g} to {high:.6g}"


def _count(number: int, what: str) -> str:
    return f"{number} {what}" if number == 1 else f"{number} {what}s"
