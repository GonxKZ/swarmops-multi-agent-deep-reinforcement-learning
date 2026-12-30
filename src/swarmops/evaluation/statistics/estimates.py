"""Means, how far apart two of them are, and how well that is known."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.special import stdtr, stdtrit

_WAYS: Final = 2**20  # to deal the values out: more than for eleven seeds against another eleven


@dataclass(frozen=True, slots=True)
class Estimate:
    """A mean, or a difference of means, with all that a t test needs to know about it."""

    value: float
    error: float  # standard error: infinite when there is a single value, which says nothing about the others
    freedom: float  # degrees of freedom

    @property
    def p(self) -> float:
        """Chance of finding a value as far from zero as this one if the true one were zero."""
        if not self.error:
            return float(not self.value)
        return 2 * float(stdtr(self.freedom, -abs(self.value) / self.error))

    def within(self, margin: float) -> float:
        """Equivalence, by two one-sided tests: the larger of their p values. The smaller it is, the surer that the true
        value lies between -margin and margin."""
        if not self.error:
            return float(abs(self.value) > margin)
        return float(stdtr(self.freedom, (abs(self.value) - margin) / self.error))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        if not self.error:
            return self.value, self.value
        reach = float(stdtrit(self.freedom, (1 + level) / 2)) * self.error
        return self.value - reach, self.value + reach


def mean(values: NDArray[np.float64]) -> Estimate:
    value, variance = _mean_and_variance(values)
    return Estimate(value, math.sqrt(variance), max(len(values) - 1, 1))


def paired(a: NDArray[np.float64], b: NDArray[np.float64]) -> Estimate:
    """How much more there is in `a`, when each value of one goes with one of the other."""
    if len(a) != len(b):
        raise ValueError(f"there are no pairs between {len(a)} and {len(b)} values")
    return mean(a - b)


def welch(a: NDArray[np.float64], b: NDArray[np.float64]) -> Estimate:
    """How much more there is in `a`. The two groups may have another size and another spread."""
    (first, one), (second, other) = _mean_and_variance(a), _mean_and_variance(b)
    freedom = max(len(a) + len(b) - 2, 1)
    if 0 < one + other < math.inf:
        freedom = (one + other) ** 2 / (one**2 / (len(a) - 1) + other**2 / (len(b) - 1))
    return Estimate(first - second, math.sqrt(one + other), freedom)


def _mean_and_variance(values: NDArray[np.float64]) -> tuple[float, float]:
    """The variance is that of the mean."""
    if not len(values):
        raise ValueError("there are no values")
    return float(values.mean()), float(values.var(ddof=1)) / len(values) if len(values) > 1 else math.inf


class Step(NamedTuple):
    p: float  # corrected: it is compared with the alpha of the whole family
    level: float  # what the p value without correcting is compared with


def holm(p: Sequence[float], alpha: float = 0.05) -> list[Step]:
    """Several hypotheses at once, in the same order: the smallest p value is compared with alpha / n, the next one with
    alpha / (n - 1)... until one of them does not pass. Those that follow it do not pass either."""
    steps, corrected, level = [Step(1, alpha)] * len(p), 0.0, 0.0
    for rank, which in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        left = len(p) - rank
        if corrected <= alpha:
            level = alpha / left
        corrected = max(corrected, min(1.0, left * p[which]))
        steps[which] = Step(corrected, level)
    return steps


def permutation(a: NDArray[np.float64], b: NDArray[np.float64], *, pairs: bool = False) -> float | None:
    """Share of the ways to deal these values out in which the two means end up as far apart as they are.

    With pairs, each one keeps its two values and only decides which goes where. It goes through all the ways; if they
    are too many, there is no answer.
    """
    if (2 ** len(a) if pairs else math.comb(len(a) + len(b), len(a))) > _WAYS:
        return None
    if pairs:
        apart = np.zeros(1)
        for difference in (a - b).tolist():
            apart = np.concatenate([apart + difference, apart - difference])
        apart /= len(a)
    else:
        sums = [np.zeros(1), *[np.zeros(0)] * len(a)]  # of every choice of k values, among those seen so far
        for value in (*a.tolist(), *b.tolist()):
            for k in range(len(a), 0, -1):
                sums[k] = np.concatenate([sums[k], sums[k - 1] + value])
        apart = sums[-1] / len(a) - (a.sum() + b.sum() - sums[-1]) / len(b)
    rounding = 1e-9 * max(np.abs(a).max(), np.abs(b).max())
    return float((np.abs(apart) >= abs(a.mean() - b.mean()) - rounding).mean())
