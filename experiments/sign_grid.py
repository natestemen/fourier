"""Dense signed incidence and two-key average for two banks of ordinary words.

Small examples only. All permutations and mask positions below are zero-based.
"""
from itertools import permutations
from math import factorial, prod

import numpy as np

from .pieri_stream import transpose


def hook_dimension(shape):
    height = transpose(shape)
    hooks = (a-j + height[j]-i-1 for i, a in enumerate(shape) for j in range(a))
    return factorial(sum(shape)) // prod(hooks)


def words(shape):
    return sorted(set(permutations(i for i, a in enumerate(shape) for _ in range(a))))


def sign(values):
    return (-1)**sum(a > b for i, a in enumerate(values) for b in values[i+1:])


def incidence(shape):
    """Enumerate fillings of the diagram by positions, yielding (A,B,g)."""
    n = sum(shape)
    group = list(permutations(range(n)))
    left = {w: j for j, w in enumerate(words(shape))}
    right = {w: j for j, w in enumerate(words(transpose(shape)))}
    out = np.zeros((len(left), len(right), len(group)))
    cells = [(i, j) for i, a in enumerate(shape) for j in range(a)]
    for order in group:
        rows, cols = zip(*(cells[idx] for idx in order))
        parity = prod(sign([rows[x] for x in range(n) if cols[x] == j])
                      for j in range(shape[0]))
        for idx, g in enumerate(group):
            a = [None] * n
            for x, y in enumerate(g):
                a[y] = rows[x]
            out[left[tuple(a)], right[cols], idx] = parity
    return out * (hook_dimension(shape) / factorial(n))


def words_action(v, shape, alternating):
    """Output word number and phase at each original word."""
    basis = words(shape)
    dest, phases = [], []
    for old in basis:
        dest.append(basis.index(tuple(old[x] for x in np.argsort(v))))
        phase = prod(sign([v[x] for x in range(len(v)) if old[x] == j])
                     for j in range(len(shape))) if alternating else 1
        phases.append(phase)
    return np.array(dest), np.array(phases)


def average(shape, trial):
    """Coherent two-key block on one target shape, with arbitrary work."""
    group = list(permutations(range(sum(shape))))
    total = np.zeros_like(trial)
    for u in group:
        a, _ = words_action(u, shape, False)
        for v in group:
            b, phase = words_action(v, transpose(shape), True)
            inv = np.argsort(v)
            new = [group.index(tuple(u[g[t]] for t in inv)) for g in group]
            total += trial[:, a][:, :, b][:, :, :, new] * phase[None, None, :, None]
    return total / len(group)**2
