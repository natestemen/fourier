"""Public band parameters and rational upper bounds for the recursive costs."""

from fractions import Fraction
from math import isqrt
from typing import NamedTuple


class Schedule(NamedTuple):
    ell: int
    c: int
    root: int
    subdivision: int


def parameters(ell):
    if ell < 6:
        raise ValueError("at least six bands")
    c = 16*ell**2
    root = 1 << (4096*c*ell**2-1).bit_length()
    return Schedule(ell, c, root, root**ell)


def schedule(n):
    if n <= 0:
        raise ValueError("positive public capacity required")
    t = (2*n-1).bit_length()
    u = (2*t-1).bit_length()
    ell = isqrt((t-1)//u)+1
    return parameters(max(6, ell))


def ratios(ell):
    _, c, r, _ = parameters(ell)
    beta = Fraction(1, 16*ell)
    delta = Fraction(1, 16*c)
    # Round the exponent down to give a rational upper bound for odd ell.
    small = Fraction(1, r**(1+ell//2))
    t = Fraction(1, r)
    halves = 1-Fraction(1, 4*ell)
    return (c*(t+small/delta)/beta**2,
            halves+beta, halves+2*beta, (1+t)/8+c*small)
