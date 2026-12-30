"""What would have come out with other seeds and with other maps."""

from typing import NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from swarmops.evaluation.statistics.estimates import mean, welch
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
    """Between its own episodes a map varies a lot; between maps, nothing, although some have more episodes than others.
    Then other maps change nothing either."""
    names = [name for times, name in enumerate("abcd", 1) for _ in range(2 * times)]
    assert resample([np.tile([0.0, 100], (1, 10))], names)[0] == pytest.approx(50)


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


class Mistakes(NamedTuple):
    """The share of the times in which an interval of 95 % leaves the true value out. It should be 0.05."""

    episodes: float  # each one counts as if it had nothing to do with the others, which is what must not be done
    seeds: float  # the t interval, with the mean of each training seed
    both: float  # the seeds and the maps, drawn again


def mistakes(seeds: int, times: int) -> tuple[Mistakes, Mistakes]:
    """About the mean of a method, and about the difference between two that are equally good.

    What they get is made up: one on average, on twenty maps of four episodes, and it varies as in the plan of the
    study. The tables of docs/decisiones/0005 come from here, with 1000 times.
    """
    random, names = np.random.default_rng(20_261_230), [str(k) for k in range(20) for _ in range(4)]

    def loose(table: NDArray[np.float64]) -> NDArray[np.float64]:
        """The mean of as many episodes as there are, drawn from all of them without looking whose they are."""
        return table.ravel()[random.integers(table.size, size=(400, table.size), dtype=np.uint16)].mean(axis=1)

    wrong = np.zeros((2, 3))
    for _ in range(times):
        maps, tables = random.normal(0, 0.25, (1, 20)), list[NDArray[np.float64]]()
        for _ in range(2):
            of_each_seed = random.normal(0, 0.10, (seeds, 1)) + random.normal(0, 0.08, (seeds, 20))
            means = 1 + maps + random.normal(0, 0.05, (1, 20)) + of_each_seed
            tables.append(np.repeat(means, 4, axis=1) + random.normal(0, 0.15, (seeds, 80)))
        a, b = (table.mean(axis=1) for table in tables)
        alone = [loose(table) for table in tables]
        drawn = resample(tables, names, repetitions=400, seed=int(random.integers(2**32)))
        one = percentiles(alone[0]), mean(a).interval(), percentiles(drawn[0])
        difference = percentiles(alone[1] - alone[0]), welch(b, a).interval(), percentiles(drawn[1] - drawn[0])
        for row, true, intervals in ((0, 1, one), (1, 0, difference)):
            wrong[row] += [not low <= true <= high for low, high in intervals]
    one, difference = (wrong / times).tolist()
    return Mistakes(*one), Mistakes(*difference)


def test_the_interval_is_right_as_often_as_it_says() -> None:
    one, difference = mistakes(seeds=10, times=400)
    assert 0.03 <= one.both <= 0.10
    assert one.episodes > 0.5
    assert one.seeds > 0.2  # it is right about these maps, and the true mean is that of all of them
    assert difference.seeds < 0.1  # that the maps are easy or hard does not matter here
    assert difference.episodes > 0.4  # half of the times it sees something that does not exist


@pytest.mark.parametrize("size", [1, 2, 3, 4, 7, 8, 80])
def test_the_middle_half(size: int) -> None:
    values = np.random.default_rng(size).normal(60, 20, size)
    assert middle_mean(values) == pytest.approx(stats.trim_mean(values, 0.25), rel=1e-12)


def test_the_middle_half_forgets_the_two_ends() -> None:
    assert middle_mean(np.array([[0.0, 50, 52, 900]])) == 51
