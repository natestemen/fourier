"""Direct Young matrices and exact moments for the quadratic vacuum sign."""
from fractions import Fraction
from itertools import permutations
from math import comb, factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from vacuum_radial import (  # noqa: E402
    conditional_moments, distance_sign, endpoint, legendre_column, paired,
    radial_frames, slice_frame,
)
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis  # noqa: E402


@pytest.mark.parametrize("k", range(1, 6))
def test_radial_generating_identity(k):
    sets, _, _ = slice_frame(2*k, k)
    orbits, v, w = radial_frames(k)
    b = v.T @ w @ orbits
    np.testing.assert_allclose(b.T @ b, np.eye(k//2+1), atol=1e-13)
    np.testing.assert_allclose(v @ b, w @ orbits, atol=1e-13)
    assert sum(endpoint(k, r) for r in range(k+1)) == 1
    for x in (0., .31, 1/sqrt(2), -.92, 1.):
        amps = [((x*x-1)/2)**paired(z)*(x/sqrt(2))**(k-2*paired(z)) for z in sets]
        np.testing.assert_allclose(w @ amps, v @ legendre_column(k, x), atol=1e-13)


@pytest.mark.parametrize("k", range(1, 4))
def test_full_fourier_orientation(k):
    n = 2*k
    sets, labels, w = slice_frame(n, k)
    _, v, _ = radial_frames(k)
    vacuum = [(-1)**paired(tuple(i for i in range(n) if g[i] % 2))
              for g in permutations(range(n))]
    actual = reference(n) @ vacuum / sqrt(factorial(n))
    anchor = w[:, sets.index(tuple(range(1, n, 2)))]
    c = 2**k/sqrt(len(sets))*legendre_column(k, 1/sqrt(2))
    expected = []
    for s, p, q in fourier_basis(n):
        r = s[0]-k
        if len(s) <= 2 and (k-r) % 2 == 0:
            d = sum(a == s for a, _ in labels)
            u = anchor[labels.index((s, p))]*sqrt(len(sets)/d)
            expected.append(c[r//2]*u*v[labels.index((s, q)), r//2])
        else:
            expected.append(0.)
    np.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("k", range(2, 6))
def test_matching_count_and_johnson_moments(k):
    sets, labels, w = slice_frame(2*k, k)
    dist = np.array([[len(set(s)-set(t)) for s in sets] for t in sets])
    signs = np.array([(-1)**paired(s) for s in sets])
    outer = np.outer(signs, signs)
    for d in range(k+1):
        shell = outer[dist == d]
        assert Fraction(int(shell.sum()), len(shell)) == distance_sign(k, d)
    x = np.eye(len(sets)) + (dist == 1)/k
    y = x*outer
    for r in range(k+1):
        u = w[[i for i, (s, _) in enumerate(labels) if s[0] == k+r]]
        np.testing.assert_allclose(u @ x, r*(r+1)/k*u, atol=2e-13)
        moments = conditional_moments(k, r, 6)
        assert moments[1] == 1-Fraction(r*(r+1)-k, k*(2*k-1)*(2*k-3))
        a = u
        for v in moments:
            assert abs(np.sum(a*u)/len(u)-float(v)) < 1e-10
            a = a @ y
    for t in range(k):
        u = w[[i for i, (s, _) in enumerate(labels) if s[0] >= 2*k-t]]
        assert len(u) == comb(2*k, t)
        h = (u*signs) @ u.T
        # Optimal readout of the flat truncated probe versus measuring the word.
        opt = np.mean(abs(np.linalg.eigvalsh(h)))
        report = np.sum(h*h)/len(h)
        bound = sqrt(k*(1+1/((2*k-1)*(2*k-3)))/((k-t)*(k-t+1)))
        assert report <= opt+1e-12 and opt <= bound+1e-12


def test_bulk_conditional_moments_large_k():
    k = 100_000
    for r in (0, 316, 632):
        m = conditional_moments(k, r, 6)
        assert max(abs(v/factorial(i)-1) for i, v in enumerate(m)) < Fraction(1, 20_000)


@pytest.mark.parametrize("k", range(2, 6))
def test_pure_spectral_product_moments(k):
    from vacuum_radial import product_moments
    sets, labels, w = slice_frame(2*k, k)
    n = len(sets)
    dist = np.array([[len(set(s)-set(t)) for s in sets] for t in sets])
    a = (dist == 1)/(k*k)
    blocks = [w[[i for i, (s, _) in enumerate(labels) if s[0] == k+r]]
              for r in range(k+1)]
    for r, source in enumerate(blocks):
        for j, outcome in enumerate(blocks):
            m, v = product_moments(k, r, j)
            v0 = source*outcome[0]*sqrt(n)
            v1 = v0 @ a
            mean = np.sum(v0*v1)/len(source)
            var = np.sum((v1-mean*v0)**2)/len(source)
            assert abs(mean-float(m)) < 2e-13
            assert abs(var-float(v)) < 2e-13
