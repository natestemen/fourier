"""Physical grid consistency checks and a two-copy rotation on six letters."""

from collections import deque
from functools import lru_cache
from itertools import permutations
from math import sqrt

import numpy as np

from .frame_tree import merges
from .merge_crystal import inverse_rsk, row_reading
from .merge_gauge import rsk
from .merge_telescope import physical
from .square_recoupling import _cat, action, density, dim, subduction
from .streaming_induction import shape_of_word


def knuth(w, i):
    """Three-position involution, with i the zero-based left endpoint."""
    a, b, c = w[i:i+3]
    if a < c < b or b < c < a:
        return w[:i] + (b, a, c) + w[i+3:]
    if b < a < c or c < a < b:
        return w[:i] + (a, c, b) + w[i+3:]
    return w


@lru_cache(None)
def _routes(q):
    """Choose a short path for each removable row on a small representative."""
    t = shape_of_word(q)
    w = inverse_rsk(row_reading(t), q)
    seen = {w}
    visit = deque([(w, ())])
    routes = {}
    while visit:
        v, route = visit.popleft()
        h = rsk(v)[1][-1]
        routes.setdefault(h, route)
        for i in range(len(w)-2):
            z = knuth(v, i)
            if z not in seen:
                seen.add(z)
                visit.append((z, route + (i,)))
    return routes


def read_recording(w):
    """On the input use only controlled triples and adjacent comparisons."""
    q = (1,)
    for j in range(1, len(w)):
        row = 1
        for h, route in _routes(q).items():
            v = w
            for i in route:
                v = knuth(v, i)
            if v[j-1] > v[j]:
                row = max(row, h+1)
            for i in reversed(route):
                v = knuth(v, i)
            assert v == w
        q += (row,)
    return q


def _tree(n, split):
    return [*merges(0, split, True), *merges(split, n, True), (0, split, n)]


def canonical_grid(n, x, y, mode="phase"):
    """A dense physical sweep with midpoint children and arbitrary root cuts."""
    words = list(permutations(range(n)))
    index = {w: i for i, w in enumerate(words)}
    out = np.eye(len(words), dtype=complex)
    for a, b, c in _tree(n, y):
        for d, e, f in _tree(n, x):
            unseen = set(range(len(words)))
            while unseen:
                w = list(words[next(iter(unseen))])
                slots = [j for j in range(a, c) if d <= w[j] < f]
                names = sorted(w[j] for j in slots)
                rows = []
                for order in permutations(names):
                    for j, value in zip(slots, order, strict=True):
                        w[j] = value
                    rows.append(index[tuple(w)])
                unseen.difference_update(rows)
                cut_p = sum(j < b for j in slots)
                cut_v = sum(value < e for value in names)
                if 0 < min(cut_p, cut_v) and max(cut_p, cut_v) < len(slots):
                    out[rows] = physical(len(slots), cut_p, cut_v, mode) @ out[rows]
    return out


def differences(grids, x, y, last):
    """Both orderings of the consistency equations."""
    ref = grids[last, last]
    nx = grids[x, last] @ ref.conj().T
    py = grids[last, y] @ ref.conj().T
    return grids[x, y] - nx @ grids[last, y], grids[x, y] - py @ grids[x, last]


@lru_cache(None)
def paired_columns():
    """Physical columns at T=321 for each of the four outgoing copy pairs."""
    child, t = (2, 1), (3, 2, 1)
    carrier = []
    for sub in subduction(child, child, t):
        embed = np.zeros((dim(t), dim(child)**2))
        embed[_cat((), child, t)] = np.kron(np.eye(dim(child)), sub)
        carrier.append(embed)
    # Fourier synthesis in the usual real Young convention.
    ops = np.stack([action((), t, w) for w in permutations(range(6))])
    return tuple(sqrt(density(t)) * (a.T @ ops @ b).reshape(len(ops), -1)
                 for a in carrier for b in carrier)


def rotation_legs():
    """U−I = L R^T for the Bell rotation. R has orthonormal columns."""
    a, _, _, b = paired_columns()
    c = 1/sqrt(2)
    return np.hstack(((c-1)*a+c*b, (c-1)*b-c*a)), np.hstack((a, b))


def moved_position(seed=0):
    """Compare (8) summed over three possible anchors with the star in (9)."""
    rng = np.random.default_rng(seed)
    words = list(permutations(range(5)))
    where = {w: i for i, w in enumerate(words)}
    # Two fixed anchors, one varying slot j. A local operator is specified
    # by its input color mask and one of six reassignments of the payloads.
    coeff = rng.normal(size=(2, 2, 2, 6))
    direct = np.zeros((len(words),)*2)
    stars, diag = [], []
    for i in (0, 1):
        star = np.zeros_like(direct)
        for col, w in enumerate(words):
            for j in (2, 3, 4):
                v = list(w)
                v[i], v[j] = v[j], v[i]
                star[where[tuple(v)], col] = 1.
        stars.append(star)
        diag.append(np.array([int(w[i] >= 3) for w in words]))
    fixed = np.zeros((2, 2) + direct.shape)
    for col, w in enumerate(words):
        colors = tuple(int(t >= 3) for t in w)
        for b, p in enumerate(permutations(range(3))):
            for j in (2, 3, 4):
                names = (0, 1, j)
                v = list(w)
                for dest, src in enumerate(p):
                    v[names[dest]] = w[names[src]]
                amplitude = coeff[colors[:2]+(colors[j], b)]
                direct[where[tuple(v)], col] += amplitude * (int(v[j] >= 3)-colors[j])
            if p[2] == 2:
                continue
            i = p.index(2)
            remaining = list(p)
            remaining[i] = p[2]
            v = (w[remaining[0]], w[remaining[1]])+w[2:]
            for c in (0, 1):
                if c in colors[2:]:
                    fixed[i, c, where[v], col] += (
                        coeff[colors[:2]+(c, b)] * (colors[p[2]]-c))
    via_stars = sum((diag[i][:, None] == c) * (stars[i] @ fixed[i, c])
                    for i in (0, 1) for c in (0, 1))
    return direct, via_stars, stars
