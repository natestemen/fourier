"""Finite signed-matrix audit of the wreath product Fourier routing."""

from itertools import permutations, product
from math import sqrt

import numpy as np


def compose(p, q):
    return tuple(p[t] for t in q)


def inverse(p):
    return tuple(sorted(range(len(p)), key=p.__getitem__))


def act(p, word):
    return tuple(word[t] for t in inverse(p))


def multiply(x, y):
    f, p = x
    g, q = y
    return tuple(map(compose, f, act(p, g))), compose(p, q)


def stable(labels):
    """Send canonical positions to their original sites, preserving ties."""
    return tuple(sorted(range(len(labels)), key=labels.__getitem__, reverse=True))


def route(labels, p, i0, j0):
    left = stable(labels)
    right = stable(act(inverse(p), labels))
    h = compose(inverse(left), compose(p, right))
    sigma = act(inverse(left), labels)
    i = act(inverse(left), i0)
    j = act(inverse(h), act(inverse(left), j0))
    return sigma, left, right, h, i, j


def unroute(sigma, left, right, h, i, j):
    p = compose(left, compose(h, inverse(right)))
    return act(left, sigma), p, act(left, i), act(left, act(h, j))


def buckets(lengths):
    """Public dyadic capacities with stable factor IDs and idle slots."""
    n = sum(lengths)
    slots = {1 << k: [] for k in range((n-1).bit_length()+1)} if n else {}
    for idx, m in enumerate(lengths):
        if m:
            slots[1 << (m-1).bit_length()].append(idx)
    for p, ids in slots.items():
        ids.extend([None] * (n//(p//2+1) - len(ids)))
    return slots


S3 = tuple(permutations(range(3)))


def _irreps(p):
    # The two-dimensional irrep is the action on the sum-zero plane.
    basis = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
    matrix = np.eye(3)[:, p]
    return (np.ones((1, 1)), np.array([[np.linalg.det(matrix)]]),
            basis @ matrix @ basis.T)


def two_site_fourier():
    """All amplitudes of S3 wr S2 after routing and the little-group QFT."""
    reps = {p: _irreps(p) for p in S3}
    elements = tuple(product(product(S3, repeat=2), permutations(range(2))))
    rows = {}
    for col, (f, p) in enumerate(elements):
        for labels in product(range(3), repeat=2):
            a, b = (reps[g][t] for g, t in zip(f, labels, strict=True))
            for (i1, j1), (i2, j2) in product(np.ndindex(a.shape), np.ndindex(b.shape)):
                amplitude = sqrt(len(a)*len(b))/6 * a[i1, j1] * b[i2, j2]
                sigma, left, right, h, i, j = route(labels, p, (i1, i2), (j1, j2))
                # The stabilizer is S2 on equal labels, trivial otherwise.
                order = 2 if labels[0] == labels[1] else 1
                for sign in range(order):
                    key = (sigma, sign), (left, i), (right, j)
                    rows.setdefault(key, np.zeros(len(elements)))[col] = (
                        amplitude * (-1)**(sign*h[0]) / sqrt(order)
                    )
    keys = sorted(rows)
    return elements, keys, np.stack([rows[key] for key in keys])
