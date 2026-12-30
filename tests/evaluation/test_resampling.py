"""What would have come out with other seeds and with other maps."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from swarmops.evaluation.statistics.resampling import middle_mean, percentiles, resample


def test_a_table_that_does_not_vary() -> None:
    assert resample([np.full((3, 4), 7.0)], ["a", "a", "b", "b"])[0] == pytest.approx(7)


def test_the_seeds_and_the_maps_are_drawn_together() -> None:
    """Two seeds and two maps: each of the four numbers of a repetition is one of theirs."""
    table = np.array([[0.0, 0, 1, 1], [10, 10, 11, 11]])
    found = resample([table], ["a", "a", "b", "b"], repetitions=4000)[0]
    values, times = np.unique(found.round(9), return_counts=True)
    assert values.tolist() == [0, 0.5, 1, 5, 5.5, 6, 10, 10.5, 11]
    chances = np.outer([1 / 4, 1 / 2, 1 / 4], [1 / 4, 1 / 2, 1 / 4]).ravel()
    assert times / 4000 == pytest.approx(chances, abs=0.02)


def test_a_map_goes_with_all_its_scenarios() -> None:
    """Between its own episodes a map varies a lot; between maps, nothing. Then other maps change nothing either."""
    table = np.tile([0.0, 100], (1, 6))
    names = [name for name in "abcdef" for _ in range(2)]
    assert resample([table], names)[0] == pytest.approx(50)


def test_with_a_single_map_it_is_about_other_episodes_there() -> None:
    values = np.arange(12.0)
    found = resample([values[None]], ["only"] * 12)[0]
    assert found.std() == pytest.approx(values.std() / np.sqrt(12), rel=0.05)


def test_all_the_methods_get_the_same_maps() -> None:
    """One delivers three more in every map: how good the maps are does not matter to the difference."""
    maps = np.random.default_rng(1).normal(50, 20, (1, 16))
    first, second = resample([maps, maps + 3], [str(k) for k in range(16)])
    assert first.std() > 3
    assert second - first == pytest.approx(3)


def test_the_same_networks_are_drawn_together_and_others_are_not() -> None:
    seeds = np.random.default_rng(1).normal(50, 20, (8, 1)) + np.zeros((8, 4))
    apart = resample([seeds, seeds + 3], list("abcd"))
    together = resample([seeds, seeds + 3], list("abcd"), same_seeds=True)
    assert (apart[1] - apart[0]).std() > 3
    assert together[1] - together[0] == pytest.approx(3)


def test_it_comes_out_the_same_again() -> None:
    table = np.random.default_rng(1).normal(50, 20, (8, 4))
    np.testing.assert_array_equal(resample([table], list("abcd")), resample([table], list("abcd")))
    assert percentiles(resample([table], list("abcd"))[0]) != percentiles(resample([table], list("abcd"), seed=1)[0])


def episodes_alone(table: NDArray[np.float64], random: np.random.Generator) -> tuple[float, float]:
    """What must not be done: every episode counts as if it were independent of the others."""
    values = table.ravel()
    return percentiles(random.choice(values, (400, len(values))).mean(axis=1))


def test_the_interval_is_right_as_often_as_it_says() -> None:
    """Ten seeds and twenty maps of four episodes, that vary as in the plan of the study. The true mean is one."""
    random, names = np.random.default_rng(20_261_230), [str(k) for k in range(20) for _ in range(4)]
    times, right, alone = 500, 0, 0
    for seed in range(times):
        seeds, maps = random.normal(0, 0.10, (10, 1)), random.normal(0, 0.25, (1, 20))
        both = random.normal(0, 0.08, (10, 20))
        table = 1 + np.repeat(seeds + maps + both, 4, axis=1) + random.normal(0, 0.15, (10, 80))
        low, high = percentiles(resample([table], names, repetitions=400, seed=seed)[0])
        right += low <= 1 <= high
        low, high = episodes_alone(table, random)
        alone += low <= 1 <= high
    assert 0.90 <= right / times <= 0.97
    assert alone / times < 0.5


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8, 80])
def test_the_middle_half(size: int) -> None:
    values = np.random.default_rng(size).normal(60, 20, size)
    assert middle_mean(values) == pytest.approx(stats.trim_mean(values, 0.25), rel=1e-12)


def test_the_middle_half_forgets_the_two_ends() -> None:
    assert middle_mean(np.array([[0.0, 50, 52, 900]])) == 51
