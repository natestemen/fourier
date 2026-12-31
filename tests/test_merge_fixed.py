"""Independent incidence, ordinary Young and averaging checks at balance."""
from fractions import Fraction
from math import comb, prod, sqrt

import numpy as np
import pytest

from experiments import merge_fixed as fix, merge_flow as mf
from experiments import merge_angular as ma, square_recoupling as sr


@pytest.mark.parametrize("k", [2, 3, 4])
def test_all_earlier_projections_and_two_sided_gram(k):
    t = 1/sqrt(k)
    u = mf.rank_polar(k, t)
    dual = np.linalg.inv(mf.incidence(k, t).T)
    holes = np.array([k-len(x) for x in mf.rooks(k)])
    for h in range(1, k+1):
        prev = u[:, holes < h]
        proj = (np.eye(len(u))-prev @ prev.T) @ dual[:, holes == h]
        for lam in sr.shapes(k-h):
            for a, b in ma.margin_pairs(k, lam):
                v = ma.carrier(k, lam, a, b)
                scale = fix.gram_factor(k, lam, a, b)
                np.testing.assert_allclose(proj @ v, scale*u[:, holes == h] @ v, atol=2e-12)


@pytest.mark.parametrize("k,h,ell", [(3,2,1), (4,2,1), (4,2,2), (5,2,2),
                                      (5,3,1), (6,3,2)])
def test_horizontal_splits_for_several_holes(k, h, ell):
    d = fix.deletion(k, h, ell)
    for mu in sr.shapes(k-h):
        for a, b in ma.margin_pairs(k, mu):
            v = d @ ma.carrier(k, mu, a, b)
            target = np.zeros_like(v)
            for nu in sr.shapes(k-h-ell):
                if (a,b) not in ma.margin_pairs(k,nu) or not sr.subduction(nu, (ell,), mu):
                    continue
                target += fix.local_scale(mu, nu, a, b)*ma.carrier(k, nu, a, b)
            np.testing.assert_allclose(v, target, atol=2e-12)


@pytest.mark.parametrize("n,h,ell", [(6,1,2), (7,2,2), (8,2,3)])
def test_interpolation_cancels_repeated_partner_terms(n, h, ell):
    sizes = list(range(ell, ell+2*h+1))
    coeffs = fix.weights(n, h, sizes)
    target = fix.buffered_column(n, h, ell, n)
    approx = {}
    for w, coeff in zip(sizes, coeffs, strict=True):
        col = fix.buffered_column(n, h, ell, w)
        for key, value in col.items():
            approx[key] = approx.get(key, 0.)+coeff*value
    assert max(abs(target.get(key, 0.)-approx.get(key, 0.))
               for key in set(target) | set(approx)) < 1e-10
    err = abs(target.get(tuple((i, i) for i in range(ell, n)), 0.) -
              col.get(tuple((i, i) for i in range(ell, n)), 0.))
    assert err > .01


@pytest.mark.parametrize("h,ell", [(1,2), (2,5), (5,1), (14,200000), (40,3)])
def test_cubic_nodes_are_stable_and_exact(h, ell):
    n = 10**15
    sizes = fix.cubic_sizes(n, h, ell)
    assert len(set(sizes)) == 2*h+1
    assert ell <= min(sizes) <= max(sizes) < n
    coeffs = fix.weights(n, h, sizes)
    assert sum(abs(x) for x in coeffs) < 7
    assert fix.cubic_sizes(ell+1, h, ell) == [ell+1]
    if h <= 5:
        nodes = [Fraction(1, w+h) for w in sizes]
        x = Fraction(1, n+h)
        exact = [prod((x-z)/(y-z) for z in nodes if z != y) for y in nodes]
        for degree in range(2*h+1):
            assert sum(c*y**degree for y, c in zip(nodes, exact, strict=True)) == x**degree


@pytest.mark.parametrize("k", [2, 3, 4])
def test_projection_loss_against_physical_incidence(k):
    t = 1/sqrt(k)
    u = mf.rank_polar(k, t)
    dual = np.linalg.inv(mf.incidence(k, t).T)
    holes = np.array([k-len(x) for x in mf.rooks(k)])
    for h in range(k+1):
        prev = u[:, holes < h]
        raw = dual[:, holes == h].sum(axis=1)
        filtered = raw-prev @ (prev.T @ raw)
        ratio = (raw @ raw)/(filtered @ filtered)
        assert ratio == pytest.approx(float(fix.projection_loss(k, h)), rel=1e-11)


@pytest.mark.parametrize("k,h", [(20,2), (100,5), (1000,10), (4096,32)])
def test_projection_loss_binomial_bounds(k, h):
    scaled = fix.projection_loss(k, h)/comb(2*h, h)**2
    assert prod(Fraction(k+1-i, k+h+1-i) for i in range(2*h+1)) <= scaled <= 1
