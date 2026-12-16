"""Exact forward/backward domino branching and sparse rate checks.

Dense matrices are only small references for the proposed gate construction.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, prod, sqrt

import numpy as np

if __package__:
    from .plancherel_path import dim
    from .streaming_induction import addable_rows, add_row, removable_rows, remove_row, tableaux
else:
    from plancherel_path import dim
    from streaming_induction import addable_rows, add_row, removable_rows, remove_row, tableaux


def double(shape):
    return tuple(2*i for i in shape)


def grow(half):
    shape = double(half)
    return {i: F(dim(add_row(shape, i)), (sum(shape)+1)*dim(shape))
            for i in addable_rows(shape)}


def shrink(half):
    shape = double(half)
    return {i: F(dim(remove_row(shape, i)), dim(shape)) for i in removable_rows(shape)}


@lru_cache(maxsize=None)
def line_squared(half):
    """Return just nonzero coefficients as (ordinary tableau word, probability)."""
    if not half:
        return (((), F(1)),)
    return tuple((word+(r, r), p*q) for r, q in shrink(half).items()
                 for word, p in line_squared(remove_row(half, r)))


def line(half):
    vals = dict(line_squared(half))
    return np.array([sqrt(vals.get(w, 0)) for w in tableaux(double(half))])


def names(half):
    """Active Frobenius proposals, including those that are not legal corners."""
    result = {}
    for i in range(1, isqrt(sum(half))+1):
        w = half[i-1] if i <= len(half) else 0
        h = sum(a >= i for a in half)
        if w >= i:
            result["row", i] = (2*w-i, i)
        if h > i:
            result["column", i] = (2*i-h, h)
    return result


def charges(half):
    shape = double(half)
    result = {((shape+(0,))[i-1]+1-i): 1 for i in addable_rows(shape)}
    result.update({shape[i-1]-i: -1 for i in removable_rows(shape)})
    return result


def update(original, x):
    """Remove the cells of contents x and x-1 in a single event."""
    out = original.copy()
    for y, sign in [(x, 1), (x-1, 1), (x+1, -1), (x-2, -1)]:
        out[y] = out.get(y, 0)+sign
    return {k: v for k, v in out.items() if v}


def rational(half, z):
    return prod(F(z-y)**e for y, e in charges(half).items())


def sparse_rates(half):
    """Ordinary pole residues divided by two, using only the active candidates."""
    c = charges(half)
    rates = {}
    for x, row in names(half).values():
        if c.get(x) == -1:
            assert row not in rates
            rates[row] = prod(F(abs(x-y))**e for y, e in c.items() if x != y)/2
    return rates
