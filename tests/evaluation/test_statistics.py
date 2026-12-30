"""The tests of the study, against SciPy, statsmodels and complete enumeration."""

import importlib
import math
from fractions import Fraction
from functools import partial
from itertools import combinations, product
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from swarmops.evaluation.statistics.answers import Answer, answer
from swarmops.evaluation.statistics.estimates import Estimate, holm, mean, paired, permutation, welch

_WEIGHTED: Any = importlib.import_module("statsmodels.stats.weightstats")  # it comes without types
_MULTIPLE: Any = importlib.import_module("statsmodels.stats.multitest")

exactly = partial(pytest.approx, rel=1e-9, abs=1e-12)
draws = pytest.mark.parametrize("seed", range(20))


def two_samples(seed: int, *, equal: bool = False) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Of different size, mean and spread, as those of two methods are."""
    random = np.random.default_rng(seed)
    first, second = random.integers(2, 13, 2).tolist()
    return random.normal(60, 1 + seed, first), random.normal(55, 3, first if equal else second)


@draws
def test_welch(seed: int) -> None:
    a, b = two_samples(seed)
    ours, theirs = welch(a, b), stats.ttest_ind(a, b, equal_var=False)
    assert ours.value == exactly(a.mean() - b.mean())
    assert ours.p == exactly(theirs.pvalue)
    assert ours.freedom == exactly(theirs.df)
    for level in (0.9, 0.95, 0.9875):
        assert ours.interval(level) == exactly(tuple(theirs.confidence_interval(level)))


@draws
def test_paired(seed: int) -> None:
    a, b = two_samples(seed, equal=True)
    ours, theirs = paired(a, b), stats.ttest_rel(a, b)
    assert ours.p == exactly(theirs.pvalue)
    assert ours.interval() == exactly(tuple(theirs.confidence_interval(0.95)))


@draws
def test_mean(seed: int) -> None:
    values, _ = two_samples(seed)
    theirs = stats.ttest_1samp(values, 0)
    assert mean(values).interval() == exactly(tuple(theirs.confidence_interval(0.95)))


@draws
@pytest.mark.parametrize("margin", [1, 6, 20])
def test_equivalence(seed: int, margin: float) -> None:
    a, b = two_samples(seed)
    theirs = _WEIGHTED.ttost_ind(a, b, -margin, margin, usevar="unequal")[0]
    assert welch(a, b).within(margin) == exactly(theirs)
    a, b = two_samples(seed, equal=True)
    theirs = _WEIGHTED.ttost_paired(a, b, -margin, margin)[0]
    assert paired(a, b).within(margin) == exactly(theirs)


@draws
def test_holm(seed: int) -> None:
    random = np.random.default_rng(seed)
    p = np.round(random.random(int(random.integers(1, 9))) ** 4, 3)  # small ones, and now and then two alike
    rejected, adjusted, _, _ = _MULTIPLE.multipletests(p, alpha=0.05, method="holm")
    ours = holm(p.tolist(), alpha=0.05)
    assert [step.p for step in ours] == exactly(adjusted.tolist())
    assert [value <= step.level for value, step in zip(p, ours, strict=True)] == rejected.tolist()


def test_holm_by_hand() -> None:
    """The first one is compared with 0.05 / 3, and the second one with 0.05 / 2: there it stops."""
    assert holm([0.04, 0.001, 0.03], alpha=0.05) == [
        (pytest.approx(0.06), 0.025),
        (pytest.approx(0.003), pytest.approx(0.05 / 3)),
        (pytest.approx(0.06), 0.025),
    ]
    assert holm([], alpha=0.05) == []


def as_far(a: list[int], b: list[int], ways: list[tuple[list[int], list[int]]]) -> Fraction:
    """In whole numbers and fractions: here nothing is rounded."""

    def apart(a: list[int], b: list[int]) -> Fraction:
        return abs(Fraction(sum(a), len(a)) - Fraction(sum(b), len(b)))

    return Fraction(sum(apart(*way) >= apart(a, b) for way in ways), len(ways))


@pytest.mark.parametrize("sizes", [(2, 2), (3, 5), (5, 5), (7, 2)])
def test_permutation(sizes: tuple[int, int]) -> None:
    random = np.random.default_rng(sizes)
    a, b = (random.integers(0, 12, size).tolist() for size in sizes)  # with repeated values, so that there are ties
    values = a + b
    ways = [
        ([values[k] for k in chosen], [values[k] for k in range(len(values)) if k not in chosen])
        for chosen in combinations(range(len(values)), len(a))
    ]
    assert permutation(np.array(a) / 10, np.array(b) / 10) == exactly(float(as_far(a, b, ways)))


@pytest.mark.parametrize("size", [2, 5, 9])
def test_permutation_of_pairs(size: int) -> None:
    random = np.random.default_rng(size)
    a, b = random.integers(0, 12, size).tolist(), random.integers(0, 9, size).tolist()
    ways = [
        (
            [y if swap else x for x, y, swap in zip(a, b, swaps, strict=True)],
            [x if swap else y for x, y, swap in zip(a, b, swaps, strict=True)],
        )
        for swaps in product([False, True], repeat=size)
    ]
    ours = permutation(np.array(a) / 10, np.array(b) / 10, pairs=True)
    assert ours == exactly(float(as_far(a, b, ways)))


def test_too_many_permutations_are_not_a_sample_of_them() -> None:
    """Ten seeds and ten more can be dealt in 184,756 ways. Nobody goes through those of 320 scenarios."""
    ten = np.arange(10.0)
    assert permutation(ten, ten + 9.5) == pytest.approx(2 / 184_756)  # as they came, or the other way round
    assert permutation(np.arange(320.0), np.arange(320.0) + 1, pairs=True) is None
    assert permutation(np.arange(320.0), np.arange(320.0) + 1) is None


# --- what does not vary, and what has been seen only once -------------------------------------------------------------


def test_values_that_do_not_vary() -> None:
    """Five seeds that never learn all deliver zero."""
    zero, some = np.zeros(5), np.array([10.0, 11, 12, 13, 14])
    assert welch(zero, zero) == Estimate(0, 0, 8)
    assert (welch(zero, zero).p, welch(zero, zero).within(1), welch(zero, zero).interval()) == (1, 0, (0, 0))
    assert (welch(zero + 3, zero).p, welch(zero + 3, zero).within(1)) == (0, 1)
    assert welch(some, zero).freedom == 4
    assert welch(some, zero).p == exactly(stats.ttest_1samp(some, 0).pvalue)


@pytest.mark.parametrize("estimate", [mean(np.array([7.0])), welch(np.array([7.0]), np.arange(5.0))])
def test_a_single_value_says_nothing_about_the_others(estimate: Estimate) -> None:
    assert estimate.p == 1
    assert estimate.interval() == (-math.inf, math.inf)
    assert estimate.within(1) >= 0.5
    assert answer(estimate.interval, margin=1) is Answer.UNKNOWN


def test_there_has_to_be_something() -> None:
    with pytest.raises(ValueError, match="no values"):
        mean(np.zeros(0))
    with pytest.raises(ValueError, match="3 and 2"):
        paired(np.zeros(3), np.zeros(2))


# --- the answer -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "error", "expected"),
    [
        (20, 1, Answer.DIFFERENT),
        (-20, 1, Answer.DIFFERENT),
        (3, 1, Answer.EQUIVALENT),  # it is not zero, but nobody minds
        (0, 1, Answer.EQUIVALENT),
        (10, 1, Answer.UNKNOWN),  # it is not zero for sure, and it may or may not reach the margin
        (0, 20, Answer.UNKNOWN),
    ],
)
def test_the_interval_gives_the_answer(value: float, error: float, expected: Answer) -> None:
    assert answer(Estimate(value, error, 18).interval, margin=10) is expected


@draws
def test_the_answer_and_the_p_values_agree(seed: int) -> None:
    a, b = two_samples(seed)
    estimate = welch(a, b)
    for margin, alpha in product((1, 4, 12), (0.05, 0.0125)):
        said = answer(estimate.interval, margin, alpha)
        assert (said is Answer.EQUIVALENT) == (estimate.within(margin) <= alpha)
        if said is Answer.DIFFERENT:
            assert estimate.p <= alpha
