"""Independent small checks of paired symmetrization and marked-path cleanup.

The paired projection uses actual Young transpositions on the two Specht
spaces. The schedule checks enumerate all paths without coefficient tests.
"""

from fractions import Fraction
from functools import lru_cache
from math import prod, sqrt

import numpy as np

if __package__:
    from .streaming_induction import (
        addable_rows, add_row, removable_rows, remove_row, tableaux, young_generator,
    )
else:
    from streaming_induction import (
        addable_rows, add_row, removable_rows, remove_row, tableaux, young_generator,
    )


@lru_cache(maxsize=None)
def dimension(shape):
    if not shape:
        return 1
    return sum(dimension(remove_row(shape, i)) for i in removable_rows(shape))


def down_law(shape):
    """Content -> exact branching probability and its interlacing residue."""
    n = sum(shape)
    add = [(shape[i-1] if i <= len(shape) else 0)+1-i for i in addable_rows(shape)]
    remove = {shape[i-1]-i: remove_row(shape, i) for i in removable_rows(shape)}
    return {
        u: (Fraction(dimension(old), dimension(shape)),
            Fraction(-prod(u-a for a in add), n*prod(u-v for v in remove if v != u)))
        for u, old in remove.items()
    }


@lru_cache(maxsize=256)
def _last_swaps(shape):
    """All (i,N), including identity. Generate by adjacent conjugation."""
    n = sum(shape)
    ops = [np.eye(len(tableaux(shape)))]
    if n >= 2:
        ops.append(young_generator(shape, n-1))
    for i in range(n-2, 0, -1):
        s = young_generator(shape, i)
        ops.append(s @ ops[-1] @ s.T)
    return tuple(ops)


def paired_columns(left, right):
    """Symmetrize old invariant basis vectors using N actual pair swaps.

    A vector in [left] tensor [right] is stored as a rectangular matrix.
    Each output includes the separate left JM action for an independent
    check that the requested eigenspace is exactly the selected old branch.
    """
    if sum(left) != sum(right) or not left:
        raise ValueError("need two diagrams of the same positive size")
    n = sum(left)
    lp = {w: i for i, w in enumerate(tableaux(left))}
    rp = {w: i for i, w in enumerate(tableaux(right))}
    lrows = {remove_row(left, i): i for i in removable_rows(left)}
    rrows = {remove_row(right, i): i for i in removable_rows(right)}
    L, R = _last_swaps(left), _last_swaps(right)
    jm = sum(L[1:], np.zeros_like(L[0]))
    for old in lrows.keys() & rrows.keys():
        i, j = lrows[old], rrows[old]
        phi = np.zeros((len(lp), len(rp)))
        for word in tableaux(old):
            phi[lp[word+(i,)], rp[word+(j,)]] = 1/sqrt(len(tableaux(old)))
        projected = sum(x @ phi @ y.T for x, y in zip(L, R))/n
        yield old, left[i-1]-i, phi, projected, jm @ phi


def _trim(parts):
    return tuple(x for x in parts if x)


@lru_cache(maxsize=32768)
def paths(start, stop):
    """Enumerate legal addition orders with actual Young contents."""
    if start == stop:
        return ((),)
    return tuple(
        (nxt[i-1]-i,) + rest
        for i in addable_rows(start) if i <= len(stop)
        for nxt in (add_row(start, i),) if nxt[i-1] <= stop[i-1]
        for rest in paths(nxt, stop)
    )


def unfold(word):
    """Input is in addition order, relative to the seam content r-p."""
    if any(x == 0 for x in word):
        raise ValueError("a one-sided marked problem has no seam box")
    return tuple(-x for x in reversed(word) if x < 0) + tuple(x for x in word if x > 0)


def canonical(word):
    """Lexicographically least representative under swaps at distance >1."""
    todo, result = list(word), []
    while todo:
        x, i = min((x, i) for i, x in enumerate(todo)
                   if all(abs(x-y) > 1 for y in todo[:i]))
        result.append(x)
        del todo[i]
    return tuple(result)


def precursor_paths(p, r, lam, gamma, rectangles):
    """Enumerate every rectangular predecessor by direct containment in T."""
    assert len(lam) <= p and len(gamma) <= p
    lam = lam + (0,)*(p-len(lam))
    gamma = gamma + (0,)*(p-len(gamma))
    target = _trim(tuple(r+x for x in gamma) + tuple(r-x for x in reversed(lam)))
    for z in rectangles:
        z = z+(0,)*(p-len(z))
        nu = _trim(tuple(r+x for x in z) + tuple(r-x for x in reversed(z)))
        if len(nu) <= len(target) and all(x <= y for x, y in zip(nu, target)):
            for w in paths(nu, target):
                yield nu, tuple(x-(r-p) for x in w)
