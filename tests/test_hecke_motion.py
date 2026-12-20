"""Left three-letter witnesses after simultaneous right prefix transport."""

from itertools import combinations, permutations
from math import exp, factorial, sqrt

import numpy as np
import pytest

from experiments.hecke_barrier import fourier


def witnesses(t):
    # The first factor lies in the ordinary mixed sector (2,1).
    mixed = np.array([1., -1., 1., 0., -1., 0.])/2
    local = list(permutations(range(3)))
    inv = np.array([sum(a > b for i, a in enumerate(g) for b in g[i+1:]) for g in local])
    parity = (-1)**inv
    assert mixed.sum() == mixed @ parity == 0.
    positive = np.exp(t*inv)
    negative = parity*np.exp(-t*inv)
    positive /= np.linalg.norm(positive)
    negative /= np.linalg.norm(negative)
    return np.stack([mixed[:, None]*v for v in (positive, negative)], axis=-1)


def restrict_pairs(group, sites, bra, ket, output):
    """Test every allowed local matrix via the reduced outer product."""
    rest = tuple(i for i in range(6) if i not in sites)
    buckets = {}
    for j, g in enumerate(group):
        data = tuple(g[i] for i in sites)
        values = tuple(sorted(data))
        if output and sum(x < 3 for x in values) >= 2:
            continue
        buckets.setdefault(values, []).append((tuple(g[i] for i in rest), data, j))
    for block in buckets.values():
        indices = [entry[-1] for entry in sorted(block)]
        a = bra[indices].reshape(-1, factorial(len(sites)))
        b = ket[indices].reshape(a.shape)
        np.testing.assert_allclose(a.T @ b, 0., atol=1e-12)


@pytest.mark.parametrize("t", [-0.45, 0., 0.31])
def test_left_characters_and_derivative(t):
    group = list(permutations(range(6)))
    labels = {g: i for i, g in enumerate(group)}
    active = [labels[tuple(x+3 for x in a)+b]
              for a in permutations(range(3)) for b in permutations(range(3))]
    f0 = fourier(6, 0.)
    w = witnesses(t)

    def transport(s):
        # B(s)^T acts as W_3(s)^T on the first factor throughout E.
        small = fourier(3, s).T @ fourier(3, 0.)
        columns = (small @ w.reshape(6, -1)).reshape(36, 2)
        return f0.T @ (fourier(6, s)[:, active] @ columns)

    x, z = np.zeros((2, len(group)))
    x[active], z[active] = w.reshape(36, 2).T
    ux, uz = transport(t).T
    for i in (0, 1):
        exchange = list(range(6))
        exchange[i], exchange[i+1] = exchange[i+1], exchange[i]
        swapped = [labels[tuple(exchange[a] for a in g)] for g in group]
        np.testing.assert_allclose(ux[swapped], ux, atol=1e-12)
        np.testing.assert_allclose(uz[swapped], -uz, atol=1e-12)

    step = 1e-6
    velocity = (transport(t+step)-transport(t-step))[:, 0]/(2*step)
    def z3(s):
        return 1+2*exp(2*s)+2*exp(4*s)+exp(6*s)

    assert uz @ velocity == pytest.approx(1/sqrt(z3(t)*z3(-t)), abs=1e-9)
    for r in range(1, 5):
        for sites in combinations(range(6), r):
            if sum(i >= 3 for i in sites) < 2:
                restrict_pairs(group, sites, z, x, output=False)
            restrict_pairs(group, sites, uz, ux, output=True)
