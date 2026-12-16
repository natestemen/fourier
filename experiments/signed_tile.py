"""Same-sign Pieri tiles in either orientation, with an independent reference.

R is the old endpoint, S the emitted prefix, h the number of positions
to process, and k=|S|+h-|R| the size of the other strip. A source is
(kappa,s) with s stars, h-s old boxes R/kappa and k-s boxes S/kappa.
A target mu has h boxes mu/S and k boxes mu/R. All four skew shapes
carry the same character. We use increasing-content alternating gauges
for each strip and the stars-last gauge for signed shuffles.

The dense routines enumerate skew orders to test amplitudes and residual
norms. The reversible implementation prepares skew eigenvectors, runs a
signed stream on the shorter side, and undoes the output skew preparation.
There is no enumeration of paths in that circuit proposal.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb, sqrt

import numpy as np

if __package__:
    from .pieri_stream import STAR, step, strip, strip_paths, skew_weight
    from .streaming_induction import (
        add_row, addable_rows, removable_rows, remove_row, tableaux, young_generator,
    )
else:
    from pieri_stream import STAR, step, strip, strip_paths, skew_weight
    from streaming_induction import (
        add_row, addable_rows, removable_rows, remove_row, tableaux, young_generator,
    )


@lru_cache(maxsize=None)
def _lower(shape, count, sign):
    if not count:
        return (shape,)
    return tuple(sorted({remove_row(t, r)
                         for t in _lower(shape, count-1, sign)
                         for r in removable_rows(t)
                         if strip(remove_row(t, r), shape, sign)}))


@lru_cache(maxsize=None)
def _upper(shape, count, sign):
    if not count:
        return (shape,)
    return tuple(sorted({add_row(t, r)
                         for t in _upper(shape, count-1, sign)
                         for r in addable_rows(t)
                         if strip(shape, add_row(t, r), sign)}))


@lru_cache(maxsize=None)
def tile_bases(R, S, h, sign):
    """The order of these labels is invariant under (R,h) <-> (S,k)."""
    k = sum(S)+h-sum(R)
    if min(h, k) < 0 or sign not in (-1, 1):
        raise ValueError("need nonnegative lengths and one sign")
    inputs = tuple((base, s)
                   for s in range(min(h, k)+1)
                   for base in _lower(R, h-s, sign) if strip(base, S, sign))
    outputs = tuple(end for end in _upper(S, h, sign) if strip(R, end, sign))
    if len(inputs) != len(outputs):
        raise AssertionError("incompatible boundary dimensions")
    return inputs, outputs


@lru_cache(maxsize=None)
def _paths(base, end, sign):
    return tuple((word, skew_weight(contents, sign))
                 for shape, word, contents in strip_paths(base, sum(end)-sum(base), sign)
                 if shape == end)


def _annotated(word, s, sign, all_shuffles):
    h = len(word)+s
    scale = sqrt(comb(h, s))
    if not all_shuffles:
        # Evaluates only the projection. Do not use for leakage tests.
        yield word+(STAR,)*s, scale
        return
    for old in combinations(range(h), len(word)):
        # Every old letter contributes the number of preceding stars.
        inversions = sum(pos-i for i, pos in enumerate(old))
        letters = iter(word)
        yield tuple(next(letters) if j in old else STAR for j in range(h)), (
            sign**inversions / scale
        )


def stream_with_residual(R, S, h, sign, *, all_shuffles=True):
    """Return the tile and the component orthogonal to signed output orders.

    With all_shuffles=False only the projected matrix has meaning, since
    the stars-last basis vector alone is not a signed shuffle eigenstate.
    """
    inputs, outputs = tile_bases(R, S, h, sign)
    projected = np.zeros((len(outputs), len(inputs)))
    rows = {}
    for i, mu in enumerate(outputs):
        for word, coeff in _paths(S, mu, sign):
            rows[mu, word] = (i, coeff)
    residual = defaultdict(lambda: np.zeros(len(inputs)))
    for col, (base, s) in enumerate(inputs):
        for word, w in _paths(base, R, sign):
            for annotated, weight in _annotated(word, s, sign, all_shuffles):
                state = {(base, S, ()): w*weight}
                for p in annotated:
                    nxt = defaultdict(float)
                    for (old, out, tail), v in state.items():
                        for new, end, q, coeff in step(old, out, p, sign):
                            nxt[new, end, tail+(q,)] += v*coeff
                    state = nxt
                for (old, end, tail), v in state.items():
                    assert old == R
                    z = end, tail
                    residual[z][col] += v
                    if z in rows:
                        i, coeff = rows[z]
                        projected[i, col] += coeff*v
    for z, (i, coeff) in rows.items():
        residual[z] -= coeff*projected[i]
    rem = np.array(list(residual.values())) if residual else np.empty((0, len(inputs)))
    return projected, rem


def stream_tile(R, S, h, sign, *, all_shuffles=True):
    return stream_with_residual(R, S, h, sign, all_shuffles=all_shuffles)[0]


def fast_tile(R, S, h, sign):
    """Use the shorter signed stream with the same boundary labels."""
    k = sum(S)+h-sum(R)
    if h <= k:
        return stream_tile(R, S, h, sign)
    return stream_tile(S, R, k, sign)


def _seed(base, mid, end, sign):
    prefix = tableaux(base)[0]
    index = {word: i for i, word in enumerate(tableaux(end))}
    vec = np.zeros(len(index))
    for w, c in _paths(base, mid, sign):
        for v, b in _paths(mid, end, sign):
            vec[index[prefix+w+v]] = c*b
    return vec


def direct_tile(R, S, h, sign):
    """Racah overlap via a block exchange, independent of the signed stream."""
    inputs, outputs = tile_bases(R, S, h, sign)
    n = sum(S)+h
    k = n-sum(R)
    result = np.zeros((len(outputs), len(inputs)))
    for j, (base, s) in enumerate(inputs):
        r, a, c = sum(base), h-s, k-s
        for i, end in enumerate(outputs):
            u = _seed(base, R, end, sign)
            # Send [A,C,stars] to [C,A,stars], preserving both orders.
            for offset in range(c):
                for g in range(r+a+offset, r+offset, -1):
                    u = young_generator(end, g) @ u
            v = _seed(base, S, end, sign)
            factor = (len(tableaux(end))*len(tableaux(base))*comb(h, s)*comb(r+c, c)
                      / (len(tableaux(R))*len(tableaux(S))*comb(n, k)))
            result[i, j] = sqrt(factor)*(v @ u)
    return result
