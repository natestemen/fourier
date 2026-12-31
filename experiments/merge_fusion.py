"""Dense checks of two-tree scattering in permutation coordinates."""

from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.linalg import eigh

from .frame_geometric import grid, radial
from .frame_tree import merges


@lru_cache(maxsize=None)
def cell(m, a, c, g):
    """Central transposition sum versus a hit counter with arbitrary margins."""
    order = np.array(list(permutations(range(m))))
    if a in (0, m) or c in (0, m):
        return np.eye(len(order))
    hits = np.sum(order[:, a:] >= c, axis=1)
    center = sum(right for _, right in grid(m)[1].values())
    frame = np.zeros_like(center)
    for k in np.unique(hits):
        loc = np.flatnonzero(hits == k)
        sub = np.ix_(loc, loc)
        frame[sub] = eigh(center[sub])[1]
    return frame @ radial(hits, g * (frame.T @ center @ frame)) @ frame.T


def tree(n, g, positions=True, values=True, row_first=True):
    """Apply cells to the changing restrictions of permutation words."""
    group = tuple(permutations(range(n)))
    words = np.array(group)
    index = {p: j for j, p in enumerate(group)}
    rows = list(merges(0, n, positions))
    cols = list(merges(0, n, values))
    schedule = ([(r, c) for r in rows for c in cols] if row_first else
                [(r, c) for c in cols for r in rows])
    u = np.eye(len(words), dtype=complex)
    for (i, b, end), (j, d, stop) in schedule:
        unseen = set(range(len(words)))
        while unseen:
            sample = words[next(iter(unseen))]
            slots = [k for k in range(i, end) if j <= sample[k] < stop]
            alphabet = sorted(sample[slots])
            a = sum(k < b for k in slots)
            c = sum(x < d for x in alphabet)
            m = len(slots)
            indices = []
            for labels in permutations(alphabet):
                w = sample.copy()
                w[slots] = labels
                indices.append(index[tuple(w)])
            unseen.difference_update(indices)
            u[indices] = cell(m, a, c, g) @ u[indices]
    return u


def child_action(n, g, start, end, swap):
    """Embed the smaller conjugated action on the subword of a value interval."""
    small = tree(end-start, g)
    left = grid(end-start)[1][swap][0]
    op = small.conj().T @ left @ small
    group = tuple(permutations(range(n)))
    index = {p: j for j, p in enumerate(group)}
    u = np.zeros((len(group),)*2, complex)
    unseen = set(range(len(group)))
    while unseen:
        sample = np.array(group[next(iter(unseen))])
        slots = [k for k, x in enumerate(sample) if start <= x < end]
        indices = []
        for labels in permutations(range(start, end)):
            w = sample.copy()
            w[slots] = labels
            indices.append(index[tuple(w)])
        unseen.difference_update(indices)
        u[np.ix_(indices, indices)] = op
    return u
