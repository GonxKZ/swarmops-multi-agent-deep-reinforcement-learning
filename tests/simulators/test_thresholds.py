"""Probabilities as whole numbers, against exact fractions and against SciPy."""

from fractions import Fraction

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy import stats

from swarmops.simulators.thresholds import chance, poisson

ONE = 2**64


@given(st.floats(0, 1, exclude_max=True))
@example(0.1)
@example(1 - 2**-53)
def test_a_chance_is_rounded_down_and_nothing_else(probability: float) -> None:
    exact = Fraction(probability) * ONE
    assert 0 <= exact - chance(probability) < 1


@pytest.mark.parametrize("mean", [0.01, 0.5, 2.0, 30.0, 1000.0])
def test_arrivals_follow_a_poisson_distribution(mean: float) -> None:
    thresholds = poisson(mean)
    assert list(thresholds) == sorted(thresholds)
    published = stats.poisson(mean)
    for arrivals, threshold in enumerate(thresholds):
        assert threshold / ONE == pytest.approx(published.cdf(arrivals), abs=1e-12)
    missed = [Fraction(ONE - threshold, ONE) for threshold in thresholds]  # chance of more than k arrivals
    average = sum(missed)
    square = sum((2 * k + 1) * chance_of_more for k, chance_of_more in enumerate(missed))
    assert float(average) == pytest.approx(mean, rel=1e-14)
    assert float(square - average**2) == pytest.approx(mean, rel=1e-12)


def test_without_a_mean_nothing_arrives() -> None:
    assert poisson(0.0) == ()
    assert poisson(5e-324) == ()  # less than one chance in 2**64
