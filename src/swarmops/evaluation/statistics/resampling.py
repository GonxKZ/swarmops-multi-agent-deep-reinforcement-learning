"""What would have come out with other training seeds and with other maps."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def resample(
    tables: Sequence[NDArray[np.float64]],
    maps: Sequence[str],
    *,
    same_seeds: bool = False,
    repetitions: int = 10_000,
    seed: int = 0,
) -> NDArray[np.float64]:
    """[methods, repetitions]: the mean of each method when its training seeds and the maps are drawn again.

    Each table is [training seeds, scenarios], with a single row if nothing was trained, and `maps` says which one each
    scenario is played on. A map comes with all its scenarios, and in each repetition the methods get the same ones. If
    there is only one, its scenarios are drawn instead: the result is about other episodes in that map.
    """
    random = np.random.default_rng(seed)
    _, where = np.unique(maps, return_inverse=True)
    if not where.any():
        where = np.arange(len(maps))
    share = (where == np.arange(where.max() + 1)[:, None]).astype(np.float64)
    share /= share.sum(axis=1, keepdims=True)

    def draw(count: int) -> NDArray[np.float64]:
        """[repetitions, count]: the weight of each one, after drawing as many as there are with replacement."""
        return random.multinomial(count, np.full(count, 1 / count), repetitions) / count

    chosen = draw(len(share))
    seeds = [draw(len(table)) for table in (tables[:1] if same_seeds else tables)]
    if same_seeds:
        seeds *= len(tables)
    return np.stack(
        [(rows @ (table @ share.T) * chosen).sum(axis=1) for rows, table in zip(seeds, tables, strict=True)]
    )


def percentiles(draws: NDArray[np.float64], level: float = 0.95) -> tuple[float, float]:
    """The interval that leaves out as many repetitions on one side as on the other."""
    low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]).tolist()
    return low, high


def middle_mean(values: NDArray[np.float64]) -> float:
    """The mean of the middle half, or interquartile mean: a few runs that go very well or very badly do not move it."""
    ordered = np.sort(values, axis=None)
    cut = len(ordered) // 4
    return float(ordered[cut : len(ordered) - cut].mean())
