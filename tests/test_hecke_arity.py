"""Numerical checks of the prefix fluctuation witness and rank test."""
from itertools import combinations, permutations
from math import factorial, sinh, sqrt

import numpy as np
import pytest

from experiments.hecke_barrier import fourier


def project(words, data, d):
    ids = {}
    bins = [ids.setdefault(w[d:], len(ids)) for w in words]
    out = np.zeros(len(ids), dtype=data.dtype)
    np.add.at(out, bins, data)
    return out[bins]/factorial(d)


@pytest.mark.parametrize("n,t", [(3, .03), (4, -.55), (5, .32), (5, .89)])
def test_speed_of_uniform_vector(n, t):
    words = list(permutations(range(n)))
    f0, f = fourier(n, 0), fourier(n, t)
    delta = 1e-5
    derivative = (fourier(n, t+delta)-fourier(n, t-delta))/(2*delta)
    u = np.ones(len(words))/sqrt(len(words))
    z = t*f0.T @ derivative @ f.T @ f0 @ u
    previous = z
    for d in range(1, n+1):
        p = project(words, z, d)
        expected = ((t/sinh(t))**2-(d*t/sinh(d*t))**2)/4
        assert np.linalg.norm(p-previous)**2 == pytest.approx(expected, abs=2e-9)
        previous = p


def test_projection_of_complex_patterns_is_polynomial():
    n = 7
    words = list(permutations(range(n)))
    rng = np.random.default_rng(469)
    a, b = rng.normal(size=(2, 3))
    weights = a+1j*b
    pairs = list(combinations(range(n), 2))
    patterns = np.array([[int(w[i] > w[j]) for i, j in pairs] for w in words])
    direct = weights[patterns].sum(axis=1)+weights[2]
    norms = []
    for d in range(n+1):
        brute = project(words, direct, d)
        averaged = sum(weights[:2].mean() if j < d else weights[patterns[:, k]]
                       for k, (i, j) in enumerate(pairs))+weights[2]
        np.testing.assert_allclose(averaged, brute, atol=2e-10, rtol=0)
        norms.append(np.vdot(brute, brute).real/len(words))
    np.testing.assert_allclose(np.diff(norms, n=4), 0, atol=1e-8)
    assert max(abs(np.diff(norms, n=3))) > 1e-3
