"""Small orbit-growth matrices. Permutations are one-based, paths are row words."""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import factorial, sqrt

import numpy as np

from .mark_current import orbit
from .streaming_induction import add_row, reference_a, shape_of_word, tableaux
from .strip_lift import extensions, representation
from .word_mark import corners, marked_transform, shapes


def orbit_key(g, m):
    return orbit(tuple(i-1 for i in g), m)


def peel(key):
    """Branch 0 for promotion. Other branches use the ordinal of the image mark."""
    lengths, targets, closed = key
    m, k = len(closed), len(lengths)
    if lengths[-1] == 0:
        target = targets[-1]
        perm = tuple(x-(x > target) for x in targets[:-1])
        return target+1, (lengths[:-1], perm, closed), m
    perm = tuple((x-1) % k for x in targets)
    return 0, (lengths[:-1]+(lengths[-1]-1,), perm, closed[:-1]), m-1


@lru_cache(None)
def basis(m, k):
    return tuple((mu, p, q) for mu in shapes(m)
                 for lam, p in extensions(mu, k)
                 for other, q in extensions(mu, k) if other == lam)


@lru_cache(None)
def compressed_fourier(m, k):
    """Independent direct S_n Fourier orbit matrix with a common prefix trace."""
    rows = basis(m, k)
    groups = {}
    for g in permutations(range(1, m+k+1)):
        groups.setdefault(orbit_key(g, m), []).append(g)
    n = m+k
    ans = np.empty((len(rows), len(groups)))
    for r, (mu, p, q) in enumerate(rows):
        lam = shape_of_word(tableaux(mu)[0]+p)
        ts = tableaux(lam)
        i = [ts.index(w+p) for w in tableaux(mu)]
        j = [ts.index(w+q) for w in tableaux(mu)]
        for c, group in enumerate(groups.values()):
            amp = representation(lam, group[0])[i, j].sum()
            ans[r, c] = amp*sqrt(len(ts)*len(group)/(factorial(n)*len(i)))
    return list(groups), ans


def stream(branch, label):
    """Column of the merge. A promoted child is in its original mark order here."""
    start, left, right = label
    if branch:
        mu, tail = start, right
        pending = left[:branch-1]
        path = left[branch-1:]
        base = shape_of_word(tableaux(start)[0]+pending)
        adds, _, a = reference_a(base)
        states = {(pending+(x,), x): w for x, w in zip(adds, a[:, 0], strict=True)}
    else:
        mu = add_row(start, right[0])
        tail = right[1:]
        base, path = start, left
        states = {((), right[0]): 1.}
    for letter in path:
        base = add_row(base, letter)
        out = defaultdict(float)
        for (prefix, carrier), amp in states.items():
            if letter != carrier:
                out[prefix+(letter,), carrier] += amp
                continue
            adds, rems, a = reference_a(base)
            for x, w in zip(adds, a[:, rems.index(letter)], strict=True):
                out[prefix+(x,), x] += amp*w
        states = out
    return {(mu, p, tail+(x,)): value for (p, x), value in states.items()}


def unrotate(m, k):
    """Restore promoted-first order on both suffix paths of a child."""
    labels = basis(m-1, k)
    # Root order after restoring is promoted,1,...,k-1.
    g = tuple(range(1, m)) + tuple(range(m+1, m+k)) + (m,)
    data = np.zeros((len(labels), len(labels)))
    for j, (beta, p, q) in enumerate(labels):
        fixed = tableaux(beta)[0]
        lam = shape_of_word(fixed+p)
        ts = tableaux(lam)
        a = representation(lam, g)
        for i, (base, v, w) in enumerate(labels):
            if base == beta and shape_of_word(fixed+v) == lam:
                data[i, j] = a[ts.index(fixed+v), ts.index(fixed+p)] * a[
                    ts.index(fixed+w), ts.index(fixed+q)]
    return data


def merge(m, k, branch):
    src = basis(m, k-1) if branch else basis(m-1, k)
    dest = {entry: i for i, entry in enumerate(basis(m, k))}
    mat = np.zeros((len(dest), len(src)))
    for j, entry in enumerate(src):
        for output, amp in stream(branch, entry).items():
            mat[dest[output], j] += amp
    return mat if branch else mat @ unrotate(m, k)


def one_mark(m, keys):
    """Seed the recurrence with the two inward sweeps and the character matrix."""
    q = marked_transform(m+1).T
    rows = []
    labels = corners(m+1)
    for mu, p, _ in basis(m, 1):
        rows.append(labels.index((add_row(mu, p[0]), p[0]-1)))
    names = [rho for size in range(m+1) for rho in shapes(size)]
    cols = []
    for _, _, counts in keys:
        rho = tuple(i+1 for i in reversed(range(m)) for _ in range(counts[i]))
        cols.append(names.index(rho))
    return q[np.ix_(rows, cols)]


@lru_cache(None)
def recursive(m, k, sweeps=False):
    keys, direct = compressed_fourier(m, k)
    if k == 1:
        return keys, one_mark(m, keys) if sweeps else direct
    ans = np.zeros_like(direct)
    for branch in range(int(not m), k+1):
        size = (m, k-1) if branch else (m-1, k)
        smaller, matrix = recursive(*size, sweeps)
        cols = merge(m, k, branch) @ matrix
        for j, key in enumerate(keys):
            b, child, ordinary = peel(key)
            if b == branch:
                assert ordinary == size[0]
                ans[:, j] = cols[:, smaller.index(child)]
    return keys, ans


def contents(shape, word):
    path = []
    for r in word:
        shape = add_row(shape, r)
        path.append(shape[r-1]-r)
    return tuple(path)


def cuts(branch, label):
    """Time-vertex reference. Initial columns may belong to the ordinary prefix."""
    start, left, right = label
    if branch:
        mu, tail, w = start, right, left
        t, column = branch-1, 0
    else:
        column = right[0]
        mu, tail = add_row(start, column), right[1:]
        # The first occurrence of the same row must be the missing box.
        if column not in left:
            return {(mu, left, tail+(column,)): 1.}
        t = left.index(column)
        w = left[:t]+left[t+1:]
    pending = [defaultdict(float) for _ in range(len(w)+1)]
    pending[t][w, column] = 1.
    output = defaultdict(float)
    for t, group in enumerate(pending):
        for (w, column), amp in group.items():
            base = shape_of_word(tableaux(mu)[0]+w[:t])
            adds, rems, a = reference_a(base)
            suffix = contents(base, w[t:])
            for x, coeff in zip(adds, a[:, rems.index(column)], strict=True):
                c = add_row(base, x)[x-1]-x
                v = coeff*amp
                if c not in suffix:
                    path = w[:t]+(x,)+w[t:]
                    output[mu, path, tail+(x,)] += v
                else:
                    j = t+suffix.index(c)
                    assert w[j] == x
                    moved = w[:t]+(x,)+w[t:j]+w[j+1:]
                    pending[j+1][moved, x] += v
    return dict(output)
