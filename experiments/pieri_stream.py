"""One-pass induction of an unordered subset, in either one-dimensional sector.

At every letter the only shape data are the consumed original prefix and
the emitted prefix. Local matrices are built from filtered corner lists,
without constructing the intermediate left tableaux or skew vectors.
Dense reference functions below independently evaluate Young actions.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb, factorial, prod, sqrt

import numpy as np

if __package__:
    from .hecke_hooks import interlacing
    from .streaming_induction import (
        add_row, addable_rows, removable_rows, remove_row, tableaux, young_transversal,
    )
else:
    from hecke_hooks import interlacing
    from streaming_induction import (
        add_row, addable_rows, removable_rows, remove_row, tableaux, young_transversal,
    )

from fourier.amatrix import a_matrix_from_contents

STAR = 0  # in row labels only


def transpose(shape):
    return tuple(sum(a >= j for a in shape) for j in range(1, max(shape, default=0)+1))


def contains(outer, inner):
    return len(inner) <= len(outer) and all(a >= b for a, b in zip(outer, inner))


def strip(inner, outer, sign):
    """Horizontal for +, vertical for -. Includes the empty strip."""
    if sign not in (1, -1):
        raise ValueError("need a sign")
    if not contains(outer, inner):
        return False
    if sign == -1:
        return all(x-y <= 1 for x, y in zip(outer, padded(inner, len(outer))))
    return all(x >= y for x, y in zip(padded(inner, len(outer)), outer[1:]))


def padded(shape, n):
    return shape + (0,)*(n-len(shape))


def difference(inner, outer):
    return tuple(j-i for i, (lo, hi) in enumerate(zip(padded(inner, len(outer)), outer), 1)
                 for j in range(lo+1, hi+1))


def add_content(shape, row):
    return (shape[row-1] if row <= len(shape) else 0) + 1 - row


@lru_cache(maxsize=None)
def fused_block(inner, outer, sign, t=0.):
    """Signed local map between an old removable row or star and a new row.

    For sign - the skew eigenvector gauge is increasing content order.
    """
    if not strip(inner, outer, sign):
        raise ValueError("not an admissible strip")
    rows = tuple(q for q in addable_rows(outer) if strip(inner, add_row(outer, q), sign))
    cols = tuple(p for p in removable_rows(inner) if strip(remove_row(inner, p), outer, sign))
    x = np.array([add_content(outer, q) for q in rows])
    y = np.array([inner[p-1]-p for p in cols])
    assert len(x) == len(y)+1 and np.all(x[:-1] > y) and np.all(y > x[1:])
    a = interlacing(x, y, t) if t else a_matrix_from_contents(x, y)
    if sign == -1:
        d = difference(inner, outer)
        a *= np.array([(-1)**sum(int(c > q) for c in d) for q in x])[:, None]
        a[:, 1:] *= np.array([(-1)**(len(d)+sum(int(c < p) for c in d)) for p in y])
    return rows, (STAR,) + cols, a


def step(original, emitted, letter, sign, t=0.):
    """A prefix pair and one annotated symbol determine the entire transition."""
    inner = original if not letter else add_row(original, letter)
    if not contains(emitted, inner):
        yield inner, add_row(emitted, letter), letter, 1.
        return
    rows, cols, a = fused_block(inner, emitted, sign, t)
    for q, amp in zip(rows, a[:, cols.index(letter)]):
        yield inner, add_row(emitted, q), q, amp


@lru_cache(maxsize=4096)
def stream_column(word, subset, sign, t=0.):
    n = len(word)+len(subset)
    if tuple(sorted(set(subset))) != subset or any(not 1 <= j <= n for j in subset):
        raise ValueError("need a sorted subset")
    pending = {((), (), ()): 1.}
    letters = iter(word)
    for pos in range(1, n+1):
        letter = STAR if pos in subset else next(letters)
        output = defaultdict(float)
        for (old, emitted, q), amp in pending.items():
            for new, end, row, factor in step(old, emitted, letter, sign, t):
                output[new, end, q+(row,)] += factor*amp
        pending = output
    return {(end, q): a for (_, end, q), a in pending.items()}


@lru_cache(maxsize=None)
def strip_paths(shape, k, sign):
    if k == 0:
        return ((shape, (), ()),)
    paths = []
    for base, word, contents in strip_paths(shape, k-1, sign):
        for r in addable_rows(base):
            end = add_row(base, r)
            if strip(shape, end, sign):
                paths.append((end, word+(r,), contents+(add_content(base, r),)))
    return tuple(paths)


def skew_weight(contents, sign):
    """Coefficient of an ordered skew path in the signed unit vector."""
    factors = [1 + sign/(y-x) for i, y in enumerate(contents) for x in contents[:i]]
    inversions = sum(x > y for i, y in enumerate(contents) for x in contents[:i])
    return sign**inversions * sqrt(prod(factors)/factorial(len(contents)))


def bases(shape, k, sign):
    n = sum(shape)+k
    inputs = tuple((s, p) for s in combinations(range(1, n+1), k) for p in tableaux(shape))
    ends = sorted({mu for mu, _, _ in strip_paths(shape, k, sign)})
    outputs = tuple((mu, q) for mu in ends for q in tableaux(mu))
    return inputs, outputs


def streamed(shape, k, sign):
    inputs, outputs = bases(shape, k, sign)
    position = {o: i for i, o in enumerate(outputs)}
    a = np.zeros((len(outputs), len(inputs)))
    for j, (subset, p) in enumerate(inputs):
        for label, coeff in stream_column(p, subset, sign).items():
            a[position[label], j] = coeff
    return a


def direct(shape, k, sign):
    """Independent matrix via sorted coset representatives and signed skew seeds."""
    m = sum(shape)
    inputs, outputs = bases(shape, k, sign)
    out = np.zeros((len(outputs), len(inputs)))
    paths = strip_paths(shape, k, sign)
    d = len(tableaux(shape))
    start = 0
    for end in sorted({mu for mu, _, _ in paths}):
        basis = tableaux(end)
        seed = np.zeros((len(basis), d))
        for mu, suffix, contents in paths:
            if mu == end:
                for j, p in enumerate(tableaux(shape)):
                    seed[basis.index(p+suffix), j] = skew_weight(contents, sign)
        for h, subset in enumerate(combinations(range(1, m+k+1), k)):
            current = seed
            for t, pos in enumerate(subset, 1):
                current = young_transversal(end, m+t, pos) @ current
            out[start:start+len(basis), h*d:(h+1)*d] = sqrt(
                len(basis)/(comb(m+k, k)*d))*current
        start += len(basis)
    return out


def ordered_pair(shape):
    """Reconstruct both ordered image and ordered skew bases from one-pass blocks."""
    if __package__:
        from .pair_induction import pair_bases
    else:
        from pair_induction import pair_bases

    inputs, outputs = pair_bases(shape)
    result = np.zeros((len(outputs), len(inputs)))
    for sign in (1, -1):
        source, target = bases(shape, 2, sign)
        src = {z: i for i, z in enumerate(source)}
        dst = {z: i for i, z in enumerate(target)}
        matrix = streamed(shape, 2, sign)
        indices = [src[tuple(sorted((a, b))), p] for a, b, p in inputs]
        coeff = np.array([1 if a < b else sign for a, b, p in inputs])/sqrt(2)
        for i, (mu, q, (r, s)) in enumerate(outputs):
            if (mu, q) in dst:
                contents = (add_content(shape, r), add_content(add_row(shape, r), s))
                result[i] += skew_weight(contents, sign)*matrix[dst[mu, q], indices]*coeff
    return result


def membership_witness(bits, query, extra=0):
    """Encode b bits by b independent boxes, then ask about one old letter.

    Add extra boxes to the top row to vary the prefix size without
    changing any of the designated rows, all of which have index >= 2.
    """
    b = len(bits)
    if b < 1 or not 0 <= query < b or extra < 0 or not set(bits) <= {0, 1}:
        raise ValueError("invalid membership instance")
    old = (2*b+1+extra,) + tuple(range(2*b, 0, -1))
    emitted = old
    for j, bit in enumerate(bits):
        emitted = add_row(emitted, 2+2*j+bit)
    return old, emitted, 2+2*query
