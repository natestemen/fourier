"""Finite tests of coherent slab compression and multiproduct cancellation.

Small matrices are in hidden coordinates for verification only.
"""
from fractions import Fraction
from itertools import permutations
from math import prod

import numpy as np


def evolve(a, t):
    v, u = np.linalg.eigh(a)
    return (u * np.exp(1j*t*v)) @ u.conj().T


def count(h):
    return sum(h[i] % 2 and h[i+1] % 2 for i in range(0, len(h), 2))


def example(n):
    """Full hidden-coordinate example, plus a one-step left translation."""
    words = list(permutations(range(n)))
    q = np.array([count(h) for h in words])
    index = {h: i for i, h in enumerate(words)}
    right = [index[(h[0], h[2], h[1], *h[3:])] for h in words]
    left = [index[tuple(x ^ 1 if x < 2 else x for x in h)] for h in words]
    return q, np.array(right), np.array(left)


def effects(q, right):
    """Slabs of radius two and a common off-diagonal right convolution."""
    out = {}
    for a in range(-2, max(q)+3):
        out[a] = np.diag(np.where(abs(q-a) <= 2, .5, (q >= a).astype(float)))
        selected = np.flatnonzero(np.minimum(q, q[right]) == a)
        out[a][selected, right[selected]] += .25
    return out


def grid(e, stops, t):
    """Block after multiplying the two columns, without the known 1/3 scaling."""
    eye = np.eye(len(next(iter(e.values()))))

    def positive(cut):
        if cut < min(e):
            return eye
        if cut > max(e):
            return np.zeros_like(eye)
        return (eye-evolve(e[cut], np.pi).real)/2

    p = [positive(a) for a in stops]
    f = [left-right for left, right in zip(p[:-1], p[1:], strict=True)]
    total = np.zeros_like(eye, dtype=complex)
    for i, effect in enumerate(f):
        wide = sum(f[max(0, i-1):i+2])
        b = stops[i+1]-stops[i]
        low = stops[i]-4-b
        high = stops[i+1]+4+b
        local = sum(mat if a >= low else eye for a, mat in e.items() if a <= high)-3*eye
        total += effect @ evolve(local, t) @ wide
    return f, total


def lengths(order):
    m = 32*order**10
    return [(m+i**4-1)//i**4 for i in range(1, order+1)]


def weights(length):
    return [prod(Fraction(l, l-r) for r in length if r != l) for l in length]


def multiproduct(a, b, t, length):
    return sum(float(c)*np.linalg.matrix_power(evolve(a, t/l) @ evolve(b, -t/l), l)
               for l, c in zip(length, weights(length), strict=True))


def oriented_decoder(pi):
    """Walsh output for even probes, followed by removal of the common XOR shift."""
    n = len(pi)
    flag = 1 << (n-1).bit_length()
    words = [0]*n
    for i, v in enumerate(pi):
        words[v] = (flag if i == 0 else i)
    relative = [x ^ words[-1] for x in words]
    marker_high = sum(bool(x & flag) for x in relative) < n//2
    marker, = [v for v, x in enumerate(relative) if bool(x & flag) == marker_high]
    nuisance = relative[marker] ^ flag
    out = [0]*n
    for v, x in enumerate(relative):
        out[(x ^ nuisance) & (flag-1)] = v
    return tuple(out)
