"""Several methods in the same scenarios. It reads rows: neither the simulator nor the players take part."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmops.contracts.evaluation import EpisodeRow, Players, Scenario
from swarmops.evaluation.statistics.answers import Answer, answer
from swarmops.evaluation.statistics.estimates import Estimate, holm, paired, permutation, welch
from swarmops.evaluation.statistics.resampling import percentiles, resample

_UNTRAINED: Final = -1  # in the place of the training seed of a planner


@dataclass(frozen=True, slots=True)
class Method:
    """What somebody gets in each scenario, once for each training seed."""

    name: str
    players: Players
    seeds: tuple[int, ...]  # nothing is trained in a planner
    networks: tuple[str, ...]  # the weights of each seed
    rules: str
    scenarios: tuple[Scenario, ...]
    values: NDArray[np.float64]  # [seeds, scenarios]; a planner has one row

    @property
    def maps(self) -> tuple[str, ...]:
        return tuple(scenario.map for scenario in self.scenarios)

    @property
    def place(self) -> str:
        """The scenarios of a map look like each other, so they count together, unless there is only one map."""
        return "map" if len(set(self.maps)) > 1 else "scenario"

    @property
    def unit(self) -> str:
        """What would be another one if somebody did it all again. A planner has nothing else: in the same scenario it
        always gets the same."""
        return "training seed" if self.seeds else self.place

    @property
    def units(self) -> NDArray[np.float64]:
        """The mean of each one."""
        if self.seeds:
            return self.values.mean(axis=1)
        each = self.values.ravel()
        if self.place == "scenario":
            return each
        _, where = np.unique(np.array(self.maps), return_inverse=True)
        return np.bincount(where, each) / np.bincount(where)


@dataclass(frozen=True, slots=True)
class Comparison:
    """How much more a method gets than the first one.

    The difference is about other training seeds in these scenarios. What says `anywhere` is about other maps too, and
    it is None when a network was trained only once: that says nothing about other seeds.
    """

    difference: Estimate
    permutation: float | None  # exact p value, next to that of the t test, when there are few enough units
    p: float  # corrected for all the comparisons
    alpha: float  # how often this answer, and each interval, may be wrong
    answer: Answer
    anywhere: tuple[float, float] | None
    share: float | None  # of what the first one gets; None if that can be nothing at all
    share_anywhere: tuple[float, float] | None


def collect(name: str, rows: Iterable[EpisodeRow], metric: str) -> Method:
    """`name` is what the errors call it. Every training seed has to have played every scenario, and only once."""
    rows = list(rows)
    _check_that_it_is_one(name, rows)
    _check_that_it_is_measured(name, rows, metric)
    networks: dict[int, str] = {}
    results: dict[int, dict[Scenario, float]] = {}
    for row in rows:
        seed, network = (row.weights.training_seed, row.weights.sha256) if row.weights else (_UNTRAINED, "")
        if networks.setdefault(seed, network) != network:
            raise ValueError(f"{name}: training seed {seed} has played with two different networks")
        played = results.setdefault(seed, {})
        if row.scenario in played:
            raise ValueError(f"{name}: {_who(seed)} has played warehouse {row.scenario.env} twice")
        played[row.scenario] = row.metrics[metric]
    scenarios = sorted(set[Scenario]().union(*results.values()), key=lambda scenario: (scenario.env, scenario.episode))
    seeds = sorted(results)
    for seed, scenario in product(seeds, scenarios):
        if scenario not in results[seed]:
            raise ValueError(f"{name}: {_who(seed)} has not played warehouse {scenario.env}, and another one has")
    trained = [seed for seed in seeds if seed != _UNTRAINED]
    return Method(
        name=name,
        players=rows[0].players,
        seeds=tuple(trained),
        networks=tuple(networks[seed] for seed in trained),
        rules=rows[0].rules_fingerprint,
        scenarios=tuple(scenarios),
        values=np.array([[results[seed][scenario] for scenario in scenarios] for seed in seeds]),
    )


def _check_that_it_is_one(name: str, rows: list[EpisodeRow]) -> None:
    if not rows:
        raise ValueError(f"{name}: there are no episodes")
    for what, found in (
        ("suites", {row.scenario.suite for row in rows}),
        ("players", {row.players.fingerprint() for row in rows}),
        ("sets of rules", {row.rules_fingerprint for row in rows}),
    ):
        if len(found) > 1:
            raise ValueError(f"{name}: it has several {what}, and only the training seed can change")


def _check_that_it_is_measured(name: str, rows: list[EpisodeRow], metric: str) -> None:
    missing = sum(metric not in row.metrics for row in rows)
    if missing == len(rows):
        known = sorted({key for row in rows for key in row.metrics})
        raise ValueError(f"{name}: nobody has measured {metric!r}, but there is: {', '.join(known)}")
    if missing:
        raise ValueError(f"{name}: {metric} is missing in {missing} of {len(rows)} episodes, where it means nothing")


def _who(seed: int) -> str:
    return "it" if seed == _UNTRAINED else f"training seed {seed}"


def compare(first: Method, others: Sequence[Method], margin: float, alpha: float = 0.05) -> list[Comparison]:
    """Each of the others with the first one. All the answers together are wrong as seldom as one alone.

    They share `alpha` alike. Holm's correction, which allows more error after each clear difference, is only for the p
    values: they ask whether there is any difference, and the answers ask whether it matters.
    """
    for other in others:
        check(first, other)
    differences = [_difference(first, other) for other in others]
    corrected = holm([difference.p for difference, _ in differences])
    found: list[Comparison] = []
    for other, (difference, exact), p in zip(others, differences, corrected, strict=True):
        own, both = alpha / len(others), [first.values, other.values]
        draws = resample(both, first.maps, same_seeds=bool(first.seeds) and first.networks == other.networks)
        level, positive = 1 - own, (draws[0] > 0).all()
        known = 1 not in {len(first.seeds), len(other.seeds)}
        found.append(
            Comparison(
                difference=difference,
                permutation=exact,
                p=p,
                alpha=own,
                answer=answer(difference.interval, margin, own),
                anywhere=percentiles(draws[1] - draws[0], level) if known else None,
                share=float(other.values.mean() / first.values.mean()) if positive else None,
                share_anywhere=percentiles(draws[1] / draws[0], level) if positive and known else None,
            )
        )
    return found


def _difference(first: Method, other: Method) -> tuple[Estimate, float | None]:
    a, b = first.units, other.units
    if first.seeds and other.seeds and first.networks != other.networks:
        return welch(b, a), permutation(b, a)
    if first.seeds and not other.seeds:  # in these scenarios a planner would get the same again
        b = np.full(len(a), b.mean())
    if other.seeds and not first.seeds:
        a = np.full(len(b), a.mean())
    return paired(b, a), permutation(b, a, pairs=True)


def check(first: Method, other: Method) -> None:
    if first.rules != other.rules:
        raise ValueError(f"{first.name} and {other.name} have played with other rules")
    here, there = set(first.scenarios), set(other.scenarios)
    if here != there:
        raise ValueError(
            f"{first.name} and {other.name} have not played the same scenarios: {len(here - there)} are only in the"
            f" first one and {len(there - here)} only in the second"
        )
