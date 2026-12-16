"""Small matching Fourier matrices from consecutive-domino induction."""
from functools import lru_cache
from math import comb, sqrt

import numpy as np

if __package__:
    from .blade_joint import slice_frame
    from .plancherel_path import dim, shapes
    from .streaming_induction import addable_rows, add_row, tableaux, young_generator
    from .vacuum_radial import endpoint
else:
    from blade_joint import slice_frame
    from plancherel_path import dim, shapes
    from streaming_induction import addable_rows, add_row, tableaux, young_generator
    from vacuum_radial import endpoint


def crossing(pi):
    return tuple(sorted((a, i+len(pi)) for i, a in enumerate(pi)))


def relabel(m, a):
    """Zero-based adjacent transposition on the vertices."""
    def moved(x):
        return x + (x == a) - (x == a+1)
    return tuple(sorted(tuple(sorted((moved(i), moved(j)))) for i, j in m))


@lru_cache(maxsize=16)
def labels(k):
    if not k:
        return (((), ()),)
    return tuple((s, t) for p in shapes(k) for s in [tuple(2*i for i in p)]
                 for t in tableaux(s))


@lru_cache(maxsize=128)
def action(k, a):
    blocks = np.zeros((len(labels(k)), len(labels(k))))
    offset = 0
    for p in shapes(k):
        s = tuple(2*i for i in p)
        blocks[offset:offset+dim(s), offset:offset+dim(s)] = young_generator(s, a+1)
        offset += dim(s)
    return blocks


@lru_cache(maxsize=16)
def extend(k):
    idx = {lab: i for i, lab in enumerate(labels(k+1))}
    mat = np.zeros((len(idx), len(labels(k))))
    for i, (s, t) in enumerate(labels(k)):
        for a in addable_rows(s):
            h = add_row(s, a)
            dest = add_row(h, a), t+(a, a)
            mat[idx[dest], i] = sqrt(dim(h)/((2*k+1)*dim(s)))
    return mat


@lru_cache(maxsize=16)
def matching_basis(k):
    if k == 0:
        return ((),), np.eye(1)
    matches, small = matching_basis(k-1)
    cols = extend(k-1) @ small
    matches = tuple(m+((2*k-2, 2*k-1),) for m in matches)
    matrices, order = [cols], list(matches)
    for a in reversed(range(2*k-2)):
        cols = action(k, a) @ cols
        matches = tuple(relabel(m, a) for m in matches)
        matrices.append(cols)
        order.extend(matches)
    return tuple(order), np.hstack(matrices)


def seed(k):
    sets, rows, w = slice_frame(2*k, k)
    c = sets.index(tuple(range(k, 2*k)))
    out = []
    for s, t in labels(k):
        if len(s) > 2:
            out.append(0.)
            continue
        r = s[0]-k
        u = w[rows.index((s, t)), c]*sqrt(comb(2*k, k)/dim(s))
        out.append((-1)**((k-r)//2)*sqrt(endpoint(k, r))*u)
    return np.array(out)


def masks(word):
    """Represent a mask by at most three locally translated odd masks."""
    n = len(word)
    assert n % 4 == 2
    base = [i % 2 for i in range(n)]
    parity = sum(word) % 2
    out = [base] if parity else []
    layers = [base.copy(), base.copy()]
    cur = 0
    for i, v in enumerate(word):
        cur ^= v ^ (parity & base[i])
        if cur:
            row = layers[i % 2]
            row[i], row[i+1] = row[i+1], row[i]
    assert not cur
    return out + layers


def threshold_parity(pi, left, right, m):
    n = len(pi)
    assert (n+m) % 4 == 0
    b = sum(left[a]*right[i] for i, a in enumerate(pi))
    lo, hi = -1, m//2+1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if b+mid >= (n+m)//4:
            hi = mid
        else:
            lo = mid
    return ((n+m)//4-hi) % 2


def bit_phase(pi, x, y):
    return sum(threshold_parity(pi, left, right, len(pi))
               for left in masks(x) for right in masks(y)) % 2
