"""Dense checks of collective rotations and their first collision correction.

Matching coordinates use the pair order (target, source). The temporary
product space stores each target plus one blank symbol independently.
"""
from itertools import product
from math import sqrt

import numpy as np
from scipy.linalg import expm

from .frame_algebraic import generators, rooks


def chart(k):
    """Product names, indices of valid codes in rook order, one-duplicate names."""
    words = list(product(range(k+1), repeat=k))
    ids = {x: i for i, x in enumerate(words)}
    valid = []
    for m in rooks(k):
        v = {j: i for i, j in m}
        valid.append(ids[tuple(v.get(j, k) for j in range(k))])
    bad = np.array([i for i, w in enumerate(words)
                    if k-w.count(k)-len(set(w)-{k}) == 1], dtype=int)
    return words, np.array(valid), bad


def parallel(k):
    """Three skew generators on the product space, before collision repair."""
    words, valid, bad = chart(k)
    names = {w: i for i, w in enumerate(words)}
    a = np.zeros((len(words),)*2)
    d = np.zeros_like(a)
    for j, w in enumerate(words):
        h = w.count(k)
        d[j, j] = h*(h-1)/4
        for l in range(k):
            for i in range(k):
                v = w[:l]+(i,)+w[l+1:]
                if w[l] == k:
                    a[names[v], j] = 1.
                else:
                    d[names[v], j] += 1.
    return (a-a.T)/sqrt(k), 1j*(a+a.T)/sqrt(k), 1j*d/k


def comm(a, b):
    return a @ b-b @ a


def projected(k):
    """Independent matching-space construction via edge addition and target moves."""
    words = rooks(k)
    idx = {x: i for i, x in enumerate(words)}
    a = np.maximum(0, generators(k)[0])
    d = np.zeros_like(a)
    for j, m in enumerate(words):
        h = k-len(m)
        d[j, j] = h*(h-1)/4+len(m)
        free = set(range(k))-{u for u, _ in m}
        for edge, (_, source) in enumerate(m):
            for v in free:
                dst = tuple(sorted(m[:edge]+m[edge+1:]+((v, source),)))
                d[idx[dst], j] += 1.
    return (a-a.T)/sqrt(k), 1j*(a+a.T)/sqrt(k), 1j*d/k


def pulses(k, s, *, corrected=True):
    y, z, x = projected(k)
    v = expm(s*y)
    if corrected:
        u, w = expm(s*s*x), expm(s*z/3)
        v = v @ u @ w @ u.conj().T @ w.conj().T
    return v
