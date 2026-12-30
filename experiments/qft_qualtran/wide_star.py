"""Integer Toffoli-class counts for the same LeanStar and LeanWalk graphs.

Aggregate pair addresses in batches. No Clifford masks, lookup constants or
Qualtran tapes need to be materialized. The mixed-radix walk already uses
the closed count, so both functions can be imported from this module.
"""
from functools import lru_cache
from math import isqrt

import numpy as np

from .. import gap_logs
from ..stream_masses import _limit, _network_size
from .lean_walk import walk_cost

__all__ = ["star_cost", "walk_cost"]


@lru_cache(maxsize=8)
def histogram(n, k):
    """Combine signs, since the two ANF tables have identical product counts.

    For a fixed left rank i and right ranks i+2u, i+2u+1, the smallest
    feasible staircase size is a=i+u+1. In particular a<k. Discard larger
    staircases than fit the area (these have zero bound in lean_star).
    """
    k = min(k, (isqrt(8*n+1)+1)//2)
    if 2*n >= 1 << 62:
        raise OverflowError("rank-area arithmetic exceeds signed 64 bits")
    axis = np.arange(2*k-1, dtype=np.int64)
    limits = np.array([_limit(n, i) for i in range(2*k-1)], dtype=np.int64)
    ranks = (axis+1)//2
    base = (3*ranks*ranks-ranks)//2
    slack = n-axis[:k]*(axis[:k]+1)//2
    # Most bounds in a large grid are small. Accumulate their multiplicities
    # in a dense prefix and keep sparse larger bounds separately.
    cutoff = 32*k
    counts = np.zeros(cutoff, dtype=np.int64)
    tails = []
    diagonal = []

    def add(values):
        # Every row is nonincreasing. The next staircase costs a+1 >= 2q
        # boxes, and increasing the far rank p costs 3p+1 >= q in the
        # opposite-sign numerator. Thus exceptional keys form a prefix.
        start = 0
        if values[0] >= cutoff:
            start = len(values)-int(np.searchsorted(values[::-1], cutoff))
            tails.append(values[:start].copy())
        np.add.at(counts, values[start:], 1)

    for i in range(k-1):
        q = (i+1)//2
        block = slice(i, 2*k-2-i)
        if not q:
            bounds = limits[i]+limits[block]
        else:
            first = slack[i+1:]//q+2
            bounds = np.empty(2*len(first), dtype=np.int64)
            bounds[::2], bounds[1::2] = first, first-1
            # The prior joint-area bound is at least limits[i] since
            # limits[j] <= limits[i]. Skip it if the staircase always wins.
            if first[0] > limits[i]:
                opposite = (n-base[i]-base[block])//q+ranks[block]
                prior = np.minimum(limits[i]+limits[block], np.maximum(limits[i], opposite))
                np.minimum(bounds, prior, out=bounds)
        diagonal.append(bounds[0])
        add(bounds)

    # Double the half triangle, removing one copy of each diagonal term.
    # Omit zero and unit bounds, whose logs vanish exactly.
    counts *= 2
    diag = np.array(diagonal, dtype=np.int64)
    np.subtract.at(counts, diag[diag < cutoff], 1)
    keys = np.flatnonzero(counts[2:])+2
    mult = counts[keys]
    if tails:
        high, high_mult = np.unique(np.concatenate(tails), return_counts=True)
        high_mult *= 2
        np.subtract.at(high_mult, np.searchsorted(high, diag[diag >= cutoff]), 1)
        keys = np.concatenate((keys, high))
        mult = np.concatenate((mult, high_mult))
    keys.flags.writeable = mult.flags.writeable = False
    return keys, mult


_POWERS = 1 << np.arange(63, dtype=np.int64)


def _length(x):
    """Vectorized exact bit_length for nonnegative signed 64-bit inputs."""
    return np.searchsorted(_POWERS, x, side="right")


def _split(bounds, bits, width):
    """Minimum product count in lean_star.split, for a vector of bounds.

    high.bit_length() equals bits-cut at each valid cut. For a low table
    fitting the output word the split reproduces bounds-bits exactly.
    """
    best = bounds-bits
    for cut in range((width+1).bit_length(), int(bits.max(initial=0))):
        # The keys and lengths (including the halved keys) are sorted.
        start = int(np.searchsorted(bits, cut, side="right"))
        high = bounds[start:] >> cut
        last = bounds[start:] & ((1 << cut)-1)
        marks = (1 << cut)-1+high-bits[start:]
        value = marks+(high-1)*width+np.minimum(last, width)
        np.minimum(best[start:], value, out=best[start:])
    return best


@lru_cache(maxsize=8192)
def star_cost(n, k, d, b):
    """Same class count as lean_star.star_cost(n, k, d, b)."""
    if d != (2*n).bit_length():
        raise ValueError("unexpected coordinate width")
    layout, frac = gap_logs._layout(n, k, d, b)
    w = frac+layout.e
    rotations = sum(_network_size(size) for size in (k, k-1) if size)
    total = k*k.bit_length()+(d+w)*rotations+layout.nodes*w
    keys, mult = histogram(n, k)
    a = _length(keys)
    reduced = (keys-1)//2
    direct = _split(keys, a, w)
    odd = _split(reduced, _length(reduced), w)+a*(1+_length(a))+layout.e
    price = np.minimum(direct, odd)+2*a+2*w
    # Fixed-width arrays only store individual pair costs. Keep the
    # aggregate in Python integers if even a loose bound might overflow.
    if int(price.max(initial=0))*int(mult.sum()) < 1 << 63:
        return total+int(price @ mult)
    return total+sum(int(x)*int(y) for x, y in zip(price, mult, strict=True))
