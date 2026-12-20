"""Dense checks of the signed Hecke stream and two-index fat-hook recursion."""

from math import exp, factorial

import numpy as np
import pytest

from experiments import hecke_barrier as hb
from experiments import hecke_hooks as hh
from experiments import hook_recursion as hr
from experiments import pieri_stream as ps
from experiments.streaming_induction import fourier_basis, tableaux


def character_norm_squared(k, sign, t):
    if t == 0:
        return factorial(k)
    return np.prod([sum(exp(2*sign*t*j) for j in range(i)) for i in range(1, k+1)])


def direct_strip(shape, k, sign, t):
    """Apply the increasing representative via Young generator products."""
    m = sum(shape)
    inputs, outputs = ps.bases(shape, k, sign)
    matrix = np.zeros((len(outputs), len(inputs)))
    paths = ps.strip_paths(shape, k, sign)
    for i, (subset, p) in enumerate(inputs):
        perm = tuple(x for x in range(m+k) if x+1 not in subset)+tuple(x-1 for x in subset)
        for end in sorted({s for s, _, _ in paths}):
            words = tableaux(end)
            seed = np.zeros(len(words))
            for s, suffix, contents in paths:
                if s == end:
                    seed[words.index(p+suffix)] = hh.skew_weight(contents, sign, t)
            assert np.linalg.norm(seed) == pytest.approx(1.)
            for l in range(m, m+k-1):
                np.testing.assert_allclose(hb.young(end, l, t) @ seed,
                                           sign*exp(sign*t)*seed, atol=3e-14)
            for l in reversed(hb._reduced(perm)):
                seed = hb.young(end, l, t) @ seed
            norm = np.sqrt(hb.trace_weight(end, t)/hb.trace_weight(shape, t)
                           * character_norm_squared(k, sign, t))
            for word, value in zip(words, seed, strict=True):
                matrix[outputs.index((end, word)), i] = norm*value
    return matrix


@pytest.mark.parametrize("t", [-.47, .0, .23])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("shape,k", [((2, 1), 3), ((2, 2), 2)])
def test_signed_stream_against_young_product(shape, k, sign, t):
    inputs, outputs = ps.bases(shape, k, sign)
    matrix = np.zeros((len(outputs), len(inputs)))
    for i, (subset, p) in enumerate(inputs):
        for key, value in ps.stream_column(p, subset, sign, t).items():
            matrix[outputs.index(key), i] = value
    np.testing.assert_allclose(matrix, direct_strip(shape, k, sign, t),
                               atol=3e-13, rtol=0.)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(inputs)), atol=5e-14)


@pytest.mark.parametrize("n,a,b,t", [
    (4, 1, 1, -.65), (5, 1, 1, .4), (5, 1, 2, -.33),
    (5, 2, 1, .38), (5, 0, 2, -.4), (5, 2, 0, .32),
])
def test_signed_recursion_against_dense_hecke_fourier(n, a, b, t):
    labels = fourier_basis(n)
    selected = [i for i, (s, _, _) in enumerate(labels) if len(s) <= a or s[a] <= b]
    matrix = hr.inverse_matrix([labels[i] for i in selected], a, b, t)
    np.testing.assert_allclose(matrix, hb.fourier(n, t)[selected].T,
                               atol=4e-14, rtol=0.)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(selected)), atol=5e-14)


@pytest.mark.parametrize("t", [-.31, .27])
def test_multiplicity_and_clean_child_recovery(t):
    shape, mu = (3, 2, 1), (2, 1)
    words, i = tableaux(shape), tableaux(mu)[0]
    matrix = np.array([[hr.reseed(shape, p, 2, 1, t).get((mu, i, mu, i, q), 0.)
                        for q in words] for p in words])
    assert np.linalg.matrix_rank(matrix, tol=1e-12) == 2
    labels = fourier_basis(6)
    sel = [j for j, (s, _, q) in enumerate(labels) if s == shape and q == words[-1]]
    actual = hr.inverse_matrix([labels[j] for j in sel], 2, 1, t)
    np.testing.assert_allclose(actual, hb.fourier(6, t)[sel].T, atol=4e-14, rtol=0.)


@pytest.mark.parametrize("t", [-3., -1e-14, .0, 1e-14, 5.])
def test_warped_gaps_without_exponential_coordinates(t):
    rows = (600, 11, 10, 0, -7, -550)
    # Interlacing is strict in both directions.
    cols = (540, 10.5, 8, -3, -30)
    rows = tuple(2*x for x in rows)
    cols = tuple(int(2*x) for x in cols)
    a = hh.interlacing(rows, cols, t)
    np.testing.assert_allclose(a.T @ a, np.eye(len(rows)), atol=2e-11, rtol=0.)
