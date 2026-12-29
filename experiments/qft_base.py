"""Public schedule and accuracy checks for the finite induction base.

No Qualtran dependency. Run qft_base_qualtran to regenerate the gate counts.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from pathlib import Path

import mpmath as mp

DATA = Path(__file__).resolve().parents[1] / "data" / "qft_optimized"
SIZES = (100, 1_000, 10_000, 100_000, 1_000_000)
EPSILON = Fraction(1, 1000)


@lru_cache(maxsize=None)
def _boundary(k):
    """Last level with at most k rounds, including the exact m=4 tie."""
    if k in (0, 1):
        return (1, 4)[k]
    with mp.workprec(128):
        x = mp.csc(mp.pi / (4*k + 2))**2
        if abs(x-mp.nint(x)) < mp.mpf("1e-20"):
            raise ArithmeticError("unresolved amplification threshold")
        return int(x)


@dataclass(frozen=True)
class Schedule:
    n: int
    attempts: int
    slots: int
    grow_norm: int
    widths: tuple[tuple[int, int], ...]

    @property
    def young(self):
        return sum(count for _, count in self.widths)

    def error(self, b, g):
        """Bound in operator norm, excluding fixed rotations, using pi < 355/113."""
        return (Fraction(710, 11300)
                * (Fraction(51*self.young, 1 << b) + Fraction(67*self.grow_norm, 1 << g)))

    def grow_bits(self, b, eps=EPSILON):
        """Use only the most significant g wires of the shared b-bit gradient."""
        minimum = max(8, ((isqrt(8*(self.n-1)+1)-1)//2).bit_length())
        for g in range(minimum, b+1):
            if self.error(b, g) <= Fraction(99, 100)*eps:
                return g
        raise ValueError("more angle bits required")


@lru_cache(maxsize=32)
def schedule(n):
    """Sum at changes of k, number of corners, and ladder address width."""
    if not isinstance(n, int) or n < 2:
        raise ValueError("expected an integer size >= 2")
    m, k = 2, 1
    attempts = slots = norm = 0
    # i=2,...,m-1. A standard prefix of i+1 boxes has axial gap <= i.
    # Sum contributions of each new i over all levels that still use it.
    runs = []
    while m <= n:
        while m > _boundary(k):
            k += 1
        s = (isqrt(8*(m-1)+1)+1)//2
        d = max(4, (m-1).bit_length())
        end = min(n, _boundary(k), s*(s+1)//2, 1 << d)
        waves = 2*k+1
        count = (end-m+1)*waves
        attempts += count
        slots += count*s
        norm += count*(isqrt(s-1)+1)
        runs.append((max(3, m), end, d, waves))
        m = end+1
    later = 0
    hist = Counter()
    for start, end, d, waves in reversed(runs):
        length = end-start+1
        hist[d] += length*later + waves*length*(length+1)//2
        later += length*waves
    return Schedule(n, attempts, slots, norm, tuple(sorted((+hist).items())))


def coset_digits(values):
    """One-line input (one-based) to zero-based insertion ranks, first slot blank."""
    words = [v-1 for v in values]
    if sorted(words) != list(range(len(words))):
        raise ValueError("expected a permutation")
    for j in reversed(range(1, len(words))):
        for i in range(j):
            flag = words[i] > words[j]
            words[i] -= flag
            assert flag == (words[i] >= words[j])
    return tuple(words)


def input_ands(n):
    """n decrements then two w-bit comparisons and a controlled decrement per pair."""
    w = (2*n).bit_length()
    return n*(w-1) + n*(n-1)//2*(3*w-1)
