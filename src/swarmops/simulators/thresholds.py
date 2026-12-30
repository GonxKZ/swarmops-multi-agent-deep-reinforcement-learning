"""Probabilities as whole numbers of 64 bits, so that no rounding of a computer decides what happens in a warehouse."""

import math
from decimal import Context, Decimal, localcontext
from typing import Final

_ONE: Final = 2**64


def chance(probability: float) -> int:
    """Something of this probability happens when a 64-bit draw is below the threshold."""
    return int(math.ldexp(probability, 64))


def poisson(mean: float) -> tuple[int, ...]:
    """The k-th threshold is 2**64 * P(N <= k): as many things happen as thresholds a draw reaches.

    `decimal` rounds in the same way on every machine; nobody promises that for the exponential of the C library.
    """
    thresholds: list[int] = []
    with localcontext(Context(prec=60)):
        rate = Decimal(mean)
        term = total = (-rate).exp()
        while (threshold := int(total * _ONE)) < _ONE - 1:
            thresholds.append(threshold)
            term = term * rate / len(thresholds)
            total += term
    return tuple(thresholds)
