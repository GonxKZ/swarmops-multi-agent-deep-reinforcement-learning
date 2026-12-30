"""What to say about a difference: one of three things."""

from collections.abc import Callable
from enum import StrEnum


class Answer(StrEnum):
    DIFFERENT = "different"
    EQUIVALENT = "equivalent"
    UNKNOWN = "not enough data"


def answer(interval: Callable[[float], tuple[float, float]], margin: float, alpha: float = 0.05) -> Answer:
    """`interval` gives that of the difference at the level that it is asked for, and a difference below `margin` does
    not matter to anybody.

    They are different when the whole interval lies beyond the margin, on either side, and equivalent when it lies
    inside. If it takes in the margin, the data are not enough, although they may tell that the difference is not zero.
    For the equivalence the interval leaves `alpha` out on each side, which is the same as the two one-sided tests.
    """
    low, high = interval(1 - alpha)
    if low > margin or high < -margin:
        return Answer.DIFFERENT
    low, high = interval(1 - 2 * alpha)
    return Answer.EQUIVALENT if -margin <= low and high <= margin else Answer.UNKNOWN
