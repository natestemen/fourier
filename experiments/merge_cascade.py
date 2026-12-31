"""Finite checks of two sweeps and commutator extraction on physical matchings."""
from math import sqrt

import numpy as np
from scipy.linalg import expm

from . import merge_sweep as sw


def comm(a, b):
    return a @ b-b @ a


def transfer(k, left, right):
    """Build the direct transfer, counted free slots and exchanged insertion."""
    names = sw.rooks(k)
    ids = {x: i for i, x in enumerate(names)}
    m = np.zeros((len(names),)*2)
    jump = np.zeros_like(m)
    holes = []
    for j, x in enumerate(names):
        occupied = {b for _, b in x}
        used = {a for a, _ in x}
        holes.append(len(right-occupied))
        for i in left-occupied:
            for a, b in x:
                if b in right:
                    y = tuple((t, s) for t, s in x if s != b)+((a, i),)
                    m[ids[tuple(sorted(y))], j] += 1
                    for t in set(range(k))-used:
                        jump[ids[tuple(sorted(y+((t, b),)))], j] += 1/sqrt(k)
    return m, np.diag(holes), jump


def marked_erasure(k, left, right):
    """Compose F Pi_left K Pi_right S while keeping the original mask implicit."""
    names = sw.rooks(k)
    ids = {x: i for i, x in enumerate(names)}
    mat = np.zeros((len(names),)*2)
    for j, x in enumerate(names):
        for _, b in x:
            if b not in right:
                continue
            erased = [(a, i) for a, i in x if i != b]
            for _, i in erased:
                if i in left:
                    y = tuple(sorted((v, b if s == i else s) for v, s in erased))
                    mat[ids[y], j] += 1/sqrt(k)
    return mat


def inner(k, sources, targets):
    names = sw.rooks(k)
    ids = {x: i for i, x in enumerate(names)}
    g = np.zeros((len(names),)*2)
    for j, x in enumerate(names):
        for e in x:
            if e[0] in targets and e[1] in sources:
                g[j, ids[tuple(y for y in x if y != e)]] = 1/sqrt(k)
    return g-g.T


def nested_rotation(k, time, sizes):
    parts = [{j for j in range(k) if j % 2 == r} for r in (0, 1)]
    groups = [[inner(k, i, j)/2 for j in parts+parts[::-1]] for i in parts]
    out = np.zeros_like(groups[0][0])
    for m, c in zip(sizes, sw.weights(sizes), strict=True):
        factors = [sw.extrapolated(group, time/(2*m), sizes) for group in groups]
        v = np.eye(len(out))
        for f in factors+factors[::-1]:
            v = v @ f
        out += c*np.linalg.matrix_power(v, m)
    return out


def bracket_rotation(y, z, time, sizes):
    out = np.zeros_like(z)
    for m, c in zip(sizes, sw.weights(sizes), strict=True):
        v = expm(y*time/m)
        u = expm(z*time/m)
        out += c*np.linalg.matrix_power(v @ u @ v.T @ u.conj().T, m*m)
    return out


def fold_spectrum(k, n):
    """Compress the JM spectral measure by forgetting the erased source."""
    names = [x for x in sw.rooks(k) if len(x) == n-1]
    distinguished = [(x, i) for x in names for i in range(k)
                     if i not in {j for _, j in x}]
    ids = {state: i for i, state in enumerate(distinguished)}
    rows = {x: i for i, x in enumerate(names)}
    fold = np.zeros((len(names), len(distinguished)))
    move = np.zeros((len(distinguished),)*2)
    for j, (x, b) in enumerate(distinguished):
        fold[rows[x], j] = 1
        for _, i in x:
            y = tuple(sorted((a, b if t == i else t) for a, t in x))
            move[ids[y, i], j] = 1
    values, vectors = np.linalg.eigh(move)
    v = fold @ vectors
    return {c: (v[:, np.isclose(values, c)] @ v[:, np.isclose(values, c)].T)
            for c in range(1-k, k)}
