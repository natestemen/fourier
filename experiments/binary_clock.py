"""Finite checks for the two product identities in docs/qft/spin/binary-clock.md."""

from itertools import combinations, permutations
from math import factorial

import numpy as np


def split_sizes(t, overlap):
    """The four region sizes of X for an overlap with the reference set."""
    if t < 1 or t % 2 == 0 or not 0 <= overlap <= 2*t:
        raise ValueError("expected positive odd t and overlap in [0,2t]")
    u = overlap // 2
    return u, t-u, t-u, u


def sign_space_dimension(t):
    """Nullity over F2 of all one-axis half-overlap product tests."""
    if t not in (1, 3):
        raise ValueError("dense check is for t=1 or t=3")
    masks = [sum(1 << i for i in subset)
             for subset in combinations(range(4*t+1), 2*t)]
    indices = {a: i for i, a in enumerate(masks)}
    pivots = {}
    for i, a in enumerate(masks):
        for j in range(i):
            b = masks[j]
            if (a & b).bit_count() != t:
                continue
            k = indices[a ^ b]
            if k >= j:
                continue  # each unordered triple once
            row = (1 << i) | (1 << j) | (1 << k)
            while row:
                p = row.bit_length()-1
                if p not in pivots:
                    pivots[p] = row
                    break
                row ^= pivots[p]
    return len(masks)-len(pivots)


def twisted_phase(a, b):
    """S5 test in hidden coordinates, with phase i on just the trivial shape."""
    labels = list(permutations(range(5)))
    signs = np.array([(-1)**len(a.intersection(g[j] for j in b)) for g in labels])
    z = np.eye(factorial(5)) + (1j-1)/factorial(5)
    return (z*signs) @ z.conj().T
