"""Independent checks for the last-letter test of relative-rank operators."""

from itertools import combinations, permutations
from math import comb, exp, expm1, factorial, floor, sqrt

import numpy as np
import pytest

from experiments import hecke_barrier as hb


def fiber_frame(words, inversions, t):
    fibers = np.eye(len(words[0]))[[g[-1] for g in words]]
    fibers *= np.exp(t*inversions)[:, None]
    return fibers / np.linalg.norm(fibers, axis=0)


def projected_velocity(n, t):
    """Equation (3), evaluated without matrices or a difference quotient."""
    j = np.arange(2, n+1)
    c = -1/expm1(-2*t)
    a = sqrt(expm1(-2*t)/expm1(-2*n*t))
    alpha = np.sqrt(1-1/j)
    d = (j-c+c*np.exp(-2*t*j))/np.sqrt(
        np.expm1(-2*t*(j-1))*np.expm1(-2*t*j))
    weighted = d*np.exp(-t*(j-1))
    tail = np.cumsum((weighted/(j*alpha))[::-1])[::-1]
    return sqrt(n)*t*a*(np.r_[tail, 0.]-np.r_[0., alpha*weighted])


@pytest.mark.parametrize("n,t", [(2, .8), (4, .07), (5, .35), (5, .82)])
def test_last_letter_frame_and_velocity(n, t):
    words = list(permutations(range(n)))
    inversions = np.array([sum(x > y for x, y in combinations(g, 2)) for g in words])
    coordinates = [(s, p, q) for s in hb.shapes(n)
                   for p in hb.tableaux(s) for q in hb.tableaux(s)]
    f0, ft = hb.fourier(n, 0.), hb.fourier(n, t)
    fibers = fiber_frame(words, inversions, t)
    a = np.exp(-t*np.arange(n))
    a /= np.linalg.norm(a)
    partial = np.cumsum(a*a)
    right = (1,)*(n-1)+(2,)
    for j in range(2, n+1):
        left = (1,)*(j-1)+(2,)+(1,)*(n-j)
        row = coordinates.index(((n-1, 1), left, right))
        expected = np.zeros(n)
        expected[:j-1] = -a[j-1]*a[:j-1]/sqrt(partial[j-2]*partial[j-1])
        expected[j-1] = sqrt(partial[j-2]/partial[j-1])
        np.testing.assert_allclose(ft[row], fibers @ expected, atol=1e-12)

    delta = 1e-5
    derivative = (hb.fourier(n, t+delta)-hb.fourier(n, t-delta))/(2*delta)
    u = np.ones(len(words))/sqrt(len(words))
    velocity = t*f0.T @ (derivative @ (ft.T @ (f0 @ u)))
    observed = -sqrt(n)*fiber_frame(words, inversions, 0.).T @ velocity
    np.testing.assert_allclose(observed, projected_velocity(n, t), atol=2e-9, rtol=0.)

    parity = (-1)**inversions
    np.testing.assert_allclose(f0.T @ hb.fourier(n, -t),
                               parity[:, None]*(f0.T @ ft)*parity, atol=1e-12)


def hypergeometric(n, coefficients):
    r = len(coefficients)
    return np.array([sum(c*comb(x-1, h)*comb(n-x, r-1-h)
                         for h, c in enumerate(coefficients))/comb(n-1, r-1)
                     for x in range(1, n+1)])


def test_position_dependent_patterns():
    n, max_order = 6, 4
    rng = np.random.default_rng(831)
    words = np.array(list(permutations(range(n))))
    actual = np.zeros(len(words), dtype=complex)
    expected = np.zeros(n, dtype=complex)
    for r in range(1, max_order+1):
        local = list(permutations(range(r)))
        index = {g: i for i, g in enumerate(local)}
        rank = np.array([g[-1] for g in local])
        for positions in combinations(range(n), r):
            re, im = rng.normal(size=(2, factorial(r), factorial(r)))
            matrix = re+1j*im
            matrix /= np.linalg.norm(matrix, 2)*comb(n-1, r-1)
            row_sums = -matrix.sum(axis=1)
            order = words[:, positions].argsort(axis=1).argsort(axis=1)
            actual += row_sums[[index[tuple(row)] for row in order]]
            if n-1 not in positions:
                expected += row_sums.mean()
                continue
            c = np.array([row_sums[rank == h].mean() for h in range(r)])
            assert abs(c).max() <= sqrt(r)*np.linalg.norm(matrix, 2)+1e-14
            averages = hypergeometric(n, c)
            expected += averages
            if r >= 2:
                np.testing.assert_allclose(np.diff(averages),
                                           (r-1)/(n-1)*hypergeometric(n-1, np.diff(c)),
                                           atol=1e-14)
    projected = np.array([actual[words[:, -1] == x].mean() for x in range(n)])
    np.testing.assert_allclose(projected, expected, atol=2e-14)
    np.testing.assert_allclose(np.diff(projected, n=max_order), 0., atol=2e-14)
    assert abs(np.diff(projected, n=max_order-1)).max() > 1e-5


@pytest.mark.parametrize("t", [.019, .15, .5, .501, .96, 1.])
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_common_sign_and_size_across_the_window(t, k):
    n = int(np.ceil(16*k/t))
    d = floor(1/t)
    x0 = 14*k*d
    values = projected_velocity(n, t)
    samples = values[x0-1:x0-1+(k+1)*d].reshape(k+1, d)
    signed = (-1)**k*np.diff(samples, n=k, axis=0)[0]
    assert signed.max() <= -sqrt(n*t)*exp(-16*k)
    a = sqrt(expm1(-2*t)/expm1(-2*n*t))
    x = np.arange(x0, x0+d)
    scaled = signed/(sqrt(n)*t*a*np.exp(-t*(x-1))*(-expm1(-t*d))**k)
    assert scaled.max() <= -3*k*d
