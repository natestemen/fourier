"""Physical endpoint swaps versus the relative polar and the two orientations."""
from fractions import Fraction
from math import prod, sqrt

import numpy as np
import pytest
from scipy.linalg import polar

from experiments import merge_determinant as md, merge_flow as mf, merge_shift as ms
from experiments import square_recoupling as sr


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("distance", [1, 2, 7])
def test_physical_step(k, distance):
    p = k+distance
    u = mf.rank_polar(k, 1/sqrt(p))
    v = mf.rank_polar(k, 1/sqrt(p-1))
    d = np.array([sqrt((distance+len(x))/p) for x in mf.rooks(k)])
    q = ms.step(k, p)
    np.testing.assert_allclose(q, u.T @ (d[:, None]*v), atol=2e-13)
    np.testing.assert_allclose(np.linalg.svd(q, compute_uv=False), sorted(d, reverse=True),
                               atol=2e-13)
    np.testing.assert_allclose(u @ polar(q)[0], v, atol=2e-13)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_shift_product_on_superpositions(k):
    v = np.eye(len(mf.rooks(k)))
    for p in range(k+1, 2*k+1):
        v = polar(ms.step(k, p))[0] @ v
    actual = mf.rank_polar(k, 1/sqrt(2*k)) @ v
    np.testing.assert_allclose(actual, mf.rank_polar(k, 1/sqrt(k)), atol=3e-13)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 12])
def test_removal_resolvent(n):
    z = n+1
    for lam in sr.shapes(n):
        corners = []
        for i, size in enumerate(lam, 1):
            if i == len(lam) or size > lam[i]:
                reduced = tuple(v-int(j == i) for j, v in enumerate(lam, 1))
                corners.append(Fraction(md.dimension(tuple(filter(bool, reduced))),
                                        md.dimension(lam)*(z-size+i)))
        ratio = prod(Fraction((z+i)*(z-1+i-size), (z-1+i)*(z+i-size))
                     for i, size in enumerate(lam, 1))
        assert ratio == 1-Fraction(n,z)*sum(corners)
