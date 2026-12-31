"""Two inward binary sweeps for an S_(n-1) conjugation-invariant input."""
from collections import defaultdict
from math import sqrt

import numpy as np

from .streaming_induction import partitions
from .word_roof import character_matrix


def shapes(n):
    return list(map(tuple, partitions(n))) if n else [()]


def corners(n):
    return [(lam, row) for lam in shapes(n) for row, a in enumerate(lam)
            if row+1 == len(lam) or a > lam[row+1]]


def gate(distance, right):
    """Order 00,01,10,11 on (incoming bit, site). Output (new bit, site)."""
    a = sqrt(1-1/distance)
    b = sqrt(1/distance)
    if right:
        return np.array([[a, 0, 0, b], [0, 1, 0, 0],
                         [0, 0, -1, 0], [-b, 0, 0, a]])
    return np.array([[a, 0, 0, b], [0, 1, 0, 0],
                     [0, 0, 1, 0], [b, 0, 0, -a]])


def sweep(lam, row):
    n, x = sum(lam), lam[row]-row-1
    # n_c = 1 at lambda_i - i (one-based i), filled left tail.
    occ = frozenset((lam[i] if i < len(lam) else 0)-i-1 for i in range(n+1))
    state = {(occ, 0): -1.}
    for right in (False, True):
        for s in range(n+1+x if not right else n+1-x, 0, -1):
            t = x+s-1 if right else x-s
            mat = gate(s, right)
            out = defaultdict(float)
            for (bits, h), amp in state.items():
                letter = int((t in bits) ^ right)
                col = mat[:, 2*h + letter]
                for q in np.flatnonzero(col):
                    k, site = divmod(int(q), 2)
                    new = bits | {t} if site ^ right else bits - {t}
                    out[new, k] += amp*col[q]
            state = out
        assert all(h == 1 for bits, h in state)
        state = {(bits, 0): amp for (bits, h), amp in state.items()}
    result = {}
    for (bits, _), amp in state.items():
        nu = tuple(t+i+1 for i, t in enumerate(sorted(bits, reverse=True)) if t+i+1)
        assert sum(nu) < n and nu not in result
        result[nu] = amp
    return result


def marked_transform(n):
    """Rows indexed by distinguished cycle length then ordinary cycle partition."""
    grouped = [shapes(size) for size in range(n)]
    cols = [sweep(*data) for data in corners(n)]
    blocks = []
    for size, shapes_at_size in enumerate(grouped):
        q = character_matrix(size) if size else np.eye(1)
        raw = np.array([[col.get(nu, 0.) for col in cols] for nu in shapes_at_size])
        blocks.append(q.T @ raw)
    return np.vstack(blocks)


def edge(distance, right, complement):
    """Sites in edge order, memory first at input and second at output."""
    g = gate(distance, right)
    result = np.zeros((4, 4))
    for col in range(4):
        memory, site = divmod(col, 2)
        idx = 2*(memory ^ 1 ^ complement) + (site ^ complement)
        for row in range(4):
            output, carry = divmod(row, 2)
            j = 2*(carry ^ 1 ^ complement) + (output ^ complement)
            result[row, col] = g[j, idx]
    return result


def interval_chain(edges, l, r):
    """Closed one-particle formula (6) on sites l through r inclusive."""
    mat = np.zeros((r-l+1, r-l+1))
    for x in range(l, r+1):
        amp = 1.
        if x > l:
            mat[x-1-l, x-l] = edges[x-1][0, 1]
            amp = edges[x-1][1, 1]
        for y in range(x, r):
            mat[y-l, x-l] = amp * edges[y][0, 0]
            amp *= edges[y][1, 0]
        mat[r-l, x-l] = amp
    return mat


def rank_sweep(mats, occupied):
    """Enumerate paths for validation only. Real registers hold one sorted list."""
    vacuum = np.prod([m[0, 0] for m in mats])
    edges = [m[np.ix_([2, 1], [2, 1])] / m[0, 0] for m in mats]
    state = {tuple(occupied): vacuum}
    for i in range(len(occupied)):
        out = defaultdict(float)
        for x, amp in state.items():
            l = 0 if not i else x[i-1]+1
            r = len(mats) if i+1 == len(x) else x[i+1]-1
            col = interval_chain(edges, l, r)[:, x[i]-l]
            for y in range(l, r+1):
                phase = mats[r][3, 3]/mats[r][0, 0] if y == r < len(mats) else 1.
                out[x[:i]+(y,)+x[i+1:]] += amp*col[y-l]*phase
        state = out
    return state
