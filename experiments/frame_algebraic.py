"""Dense checks of the harmonic extension and both corrected mask shuffles.

A partial matching is a sorted tuple of (target, source) zero-based edges.
Direct verification uses ordinary real Young matrices on representatives.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod, sqrt

import numpy as np

from .streaming_induction import partitions
from .strip_lift import representation, tableaux


def falling(n, r):
    return prod(range(n-r+1, n+1))


@lru_cache(None)
def rooks(k):
    return tuple(tuple(sorted((a[g[j]], b[j]) for j in range(r)))
                 for r in range(k+1)
                 for a in combinations(range(k), r)
                 for b in combinations(range(k), r)
                 for g in permutations(range(r)))


def masks(x):
    return tuple(tuple(sorted(e[i] for e in x)) for i in (0, 1))


def representative(m, k, y):
    """Extend the partial matching, connecting every free mark to an ordinary."""
    a, b = masks(y)
    g = {m+j: m+i for i, j in y}
    g.update((m+j, t) for t, j in enumerate(i for i in range(k) if i not in b))
    g.update((t, m+i) for t, i in enumerate(j for j in range(k) if j not in a))
    g.update((i, i) for i in range(k-len(y), m))
    return tuple(g[i]+1 for i in range(m+k))


def direct_change(m, k):
    """F_(m+k)^T direct_sum(F_r), including the orbit and path signs."""
    def indices(active, shape):
        basis = tableaux((m+k-sum(shape),)+shape)
        out = []
        for w in tableaux(shape):
            word = (1,)*m + tuple(1+w[active.index(j)] if j in active else 1
                                    for j in range(k))
            out.append(basis.index(word) if word in basis else -1)
        return out

    labels = rooks(k)
    physical = [y for y in labels if k-len(y) <= m]
    answer = np.zeros((len(physical), len(labels)))
    for col, x in enumerate(labels):
        a, b = masks(x)
        r = len(x)
        g = tuple(1+a.index(dict((j, i) for i, j in x)[s]) for s in b)
        for shape in map(tuple, partitions(r)):
            if shape and shape[0] > m+k-r:
                continue
            outer = (m+k-r,)+shape
            rows, cols = indices(a, shape), indices(b, shape)
            small = representation(shape, g)*sqrt(len(rows)/factorial(r))
            small[np.array(rows) < 0, :] = 0
            small[:, np.array(cols) < 0] = 0
            for row, y in enumerate(physical):
                volume = factorial(m)*falling(m, k-len(y))
                factor = sqrt(volume*len(tableaux(outer))/factorial(m+k))
                big = representation(outer, representative(m, k, y))
                answer[row, col] += factor*np.sum(small*big[np.ix_(rows, cols)])
    return answer


def raw_lift(m, k):
    labels = rooks(k)
    physical = [y for y in labels if k-len(y) <= m]
    lift = np.zeros((len(physical), len(labels)))
    for col, x in enumerate(labels):
        a, b = masks(x)
        h = k-len(x)
        for row, y in enumerate(physical):
            sub = {(i, j) for i, j in y if i in a and j in b}
            if sub.issubset(x):
                d = len(x)-len(sub)
                weight = sqrt(falling(m, k-len(y))/falling(m+h, h))
                lift[row, col] = weight*(-1)**d/falling(m+h, d)
    return lift


def swap(x, side, u, v):
    def change(i):
        return v if i == u else u if i == v else i

    if side == 0:
        return tuple(sorted((change(i), j) for i, j in x))
    return tuple(sorted((i, change(j)) for i, j in x))


def inverse_root(matrix):
    w, q = np.linalg.eigh(matrix)
    return (q/np.sqrt(w)) @ q.T


def corrected_change(m, k):
    """Implement the proposed formula with exact sums over skipped crossings."""
    labels = rooks(k)
    ids = {x: i for i, x in enumerate(labels)}
    physical = [y for y in labels if k-len(y) <= m]
    rows = {x: i for i, x in enumerate(physical)}
    raw = raw_lift(m, k)
    answer = np.zeros_like(raw)
    for a, b in sorted(set(map(masks, labels))):
        cols = [i for i, x in enumerate(labels) if masks(x) == (a, b)]
        block = raw[:, cols]
        ident = np.eye(len(cols))
        right = inverse_root(block.T @ block)
        crossings = []
        for side, active in enumerate((a, b)):
            holes = [v for v in range(k) if v not in active]
            for j, u in enumerate(active):
                jm = np.zeros_like(ident)
                for past in active[:j]:
                    for s, col in enumerate(cols):
                        jm[cols.index(ids[swap(labels[col], side, u, past)]), s] += 1
                w, q = np.linalg.eigh(jm)
                c = np.rint(w)
                right = right @ ((q*(c < m+len(holes))) @ q.T)
                for v in reversed(holes):
                    if v > u:
                        t = holes.index(v)+1
                        valid = m+t-c >= 2
                        z = (q*(valid/np.maximum(2, m+t-c))) @ q.T
                        right = right @ ((q*valid) @ q.T) @ inverse_root(ident-z @ z)
                        action = [rows[swap(y, side, u, v)] for y in physical]
                        crossings.append((z, action))
        for skip in product((0, 1), repeat=len(crossings)):
            term = block @ right
            for s, (z, action) in zip(skip, crossings):
                if s:
                    term = term[action] @ z
            answer[:, cols] += term
    return answer


def generators(k):
    """First term and oriented second term of the logarithm in m^(-1/2)."""
    labels = rooks(k)
    ids = {x: i for i, x in enumerate(labels)}
    up = np.zeros((len(labels), len(labels)))
    move = np.zeros_like(up)
    for col, x in enumerate(labels):
        for j in range(len(x)):
            up[col, ids[x[:j]+x[j+1:]]] = 1
        for side, active in enumerate(masks(x)):
            for u in active:
                for v in range(u+1, k):
                    if v not in active:
                        move[ids[swap(x, side, u, v)], col] = 1
    return up-up.T, (move-move.T)/2
