"""Tests of the rectangular extremal column and its physical sign specialization."""
from math import factorial, prod

import numpy as np
import pytest

from experiments import frame_algebraic as fa, merge_limit as ml, square_recoupling as sr


@pytest.mark.parametrize("p,m,k", [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 6, 3)])
def test_exact_no_match_block(p, m, k):
    raw, theory = ml.projected_extreme(p, m, k)
    np.testing.assert_allclose(raw, theory, rtol=0, atol=5e-14)
    u, _, v = np.linalg.svd(raw)
    norms = np.linalg.norm(theory, axis=1)
    np.testing.assert_allclose(u @ v, theory/norms[:, None], atol=1e-13, rtol=0)


@pytest.mark.parametrize("p,m,mu,lam", [
    (2, 1, (1, 1), (2,)), (3, 1, (1, 1, 1), (2, 1)),
    (3, 2, (2, 1), (2, 1)), (4, 6, (2, 1), (3,)),
    (3, 2, (2, 2), (2, 2)), (4, 3, (2, 1, 1), (2, 1, 1)),
])
def test_exchange_including_determinant_sign(p, m, mu, lam):
    data = ml.exchange(p, m, mu, lam)
    d = sr.dim(mu)
    if mu == lam:
        target = np.eye(d*d).reshape(d, d, -1).transpose(1, 0, 2).reshape(d*d, d*d)
        target /= ml.dim_unitary(p, mu)
    else:
        target = np.zeros_like(data)
    np.testing.assert_allclose(data, target, atol=1e-13, rtol=0)


@pytest.mark.parametrize("p,k", [(3, 3), (4, 4), (5, 3)])
def test_sign_spectator_via_unsigned_harmonic_extension(p, k):
    e = ml.extension(p, k, k)
    u, _, v = np.linalg.svd(e, full_matrices=False)
    np.testing.assert_allclose(u @ v, fa.direct_change(p, k)[:, -factorial(k):],
                               atol=1e-13, rtol=0)
    for h_max in range(k+1):
        eh = ml.extension(p, k, h_max)
        expected = []
        for lam in sr.shapes(k):
            z = ml.weights(p, k)*ml.subset_rates(lam)
            expected += [z[:h_max+1].sum()]*sr.dim(lam)**2
        np.testing.assert_allclose(np.linalg.eigvalsh(eh.T @ eh), sorted(expected),
                                   rtol=0, atol=2e-13)


@pytest.mark.parametrize("k", [1, 2, 9, 16, 25])
def test_scale_windows_for_all_shapes(k):
    for lam in sr.shapes(k):
        for p in (k, k+1, 2*k):
            z = ml.weights(p, k)*ml.subset_rates(lam)
            c = prod((p+i+1)/(p+i+1-x) for i, x in enumerate(lam))
            s = p/(p+1-lam[0])
            assert np.isclose(z.sum(), c, rtol=1e-12)
            assert s <= c+1e-10 <= np.exp(2)*(s+1e-10)
            assert np.max(np.diff(z)) < 1e-12
            h = np.arange(k+1)
            assert np.all(z >= 1-h/s-1e-12)
            assert np.all(z <= np.minimum(1., np.exp(2)*s/(h+1))+1e-12)
            assert np.all(np.cumsum(z[::-1])[::-1] <=
                          200*s*np.exp(-h/(4*s))+1e-12)


@pytest.mark.parametrize("p,m,k", [(5, 2, 5), (8, 2, 6), (9, 3, 9), (10, 4, 9)])
def test_fixed_width_normalization_and_tilt(p, m, k):
    from math import comb
    for lam in sr.shapes(k):
        a = p+1-len(lam)
        s = p/a
        z = ml.shape_weights(p, m, lam)
        zp = ml.shape_weights(p-a/4, m, lam)
        assert np.isclose(ml.total_norm2(p, m, lam), z.sum())
        assert np.isclose(ml.total_norm2(p-a/4, m, lam), zp.sum())
        assert np.all(z*np.exp(np.arange(k+1)*a/(4*(p+m))) <= zp+1e-10)
        assert z.sum()+1e-9 >= s**m/factorial(m)
    for h in range(k+1):
        for mu in sr.shapes(h):
            assert ml.receiver_cap(p, m, k, mu) <= comb(m+h-1, h)+1e-10


@pytest.mark.parametrize("p,m,k,h", [(3,1,3,2), (2,2,2,2), (3,2,3,3)])
def test_rewiring_old_edges_matches_receiver(p, m, k, h):
    raw, theory = ml.rewiring_check(p, m, k, h)
    np.testing.assert_allclose(raw, theory, atol=5e-14, rtol=0)
