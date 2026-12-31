"""Position-tree scattering on physical permutations, with no tableau input."""
from itertools import permutations

import numpy as np
from scipy.linalg import eigh

from .frame_geometric import grid, radial


def collision(p, cross, g):
    """Diagonalize the resonant high-time block before using the radial ODE."""
    basis = np.zeros_like(cross)
    for side in (0, 1):
        indices = np.flatnonzero(p == side)
        block = np.ix_(indices, indices)
        basis[block] = eigh(cross[block])[1]
    small = basis.T @ cross @ basis
    result = radial(p, g*small)
    return basis @ result @ basis.T


def merges(start, end, balanced):
    if end - start <= 1:
        return
    mid = (start + end)//2 if balanced else end - 1
    yield from merges(start, mid, balanced)
    yield from merges(mid, end, balanced)
    yield start, mid, end


def levels(words, swaps, start, mid, end):
    for j in range(1, words.shape[1]):
        p = (words[:, mid:end] == j).any(axis=1).astype(int)
        cross = sum(swaps[a,b][1]*((words[:, a] <= j) & (words[:, b] <= j))
                    for a in range(start, mid) for b in range(mid, end))
        yield p, cross


def tree(n, g, balanced=True):
    words = np.array(list(permutations(range(n))))
    swaps = grid(n)[1]
    u = np.eye(len(words))
    for node in merges(0, n, balanced):
        for p, cross in levels(words, swaps, *node):
            u = collision(p, cross, g) @ u
    return u
