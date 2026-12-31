"""Completion, its failure and two tridiagonal estimates on partial injections."""
import numpy as np
import pytest
from scipy.linalg import polar, expm

from experiments import merge_completion as mc, merge_flow as mf
from experiments.frame_algebraic import rooks


@pytest.mark.parametrize("k,p", [(1, 1), (2, 2), (3, 3), (4, 5)])
def test_incidence_completes(k, p):
    j = mc.completion(k)
    np.testing.assert_allclose((j.transpose(0, 2, 1) @ j).sum(axis=0),
                               np.eye(len(rooks(k))), atol=1e-13)
    np.testing.assert_allclose(mc.mask_incidence(k, p) @ j,
                               j @ mf.incidence(k, p**(-.5)), atol=1e-13)


def test_polar_after_mask_rotation_fails():
    a = mc.block(2, 2)
    u = mf.rank_polar(2, 2**(-.5))
    assert np.linalg.norm(polar(a)[0]-u, 2) == pytest.approx(.36097943754470635)
    assert np.linalg.norm(a.T @ u-u.T @ a, 2) == pytest.approx(.5)


@pytest.mark.parametrize("k,t", [(1, 1.), (2, .4), (3, 3**(-.5)), (4, .37), (4, .5)])
def test_square_and_both_bandwidths(k, t):
    h, a, b = mc.square(k, t)
    np.testing.assert_allclose(h, (a+b).T @ (a+b), atol=3e-13)
    m = np.array([k-len(y) for y in rooks(k)])
    gap = abs(m[:, None]-m)
    u = mf.rank_polar(k, t)
    q = u.T @ np.diag(m) @ u
    np.testing.assert_allclose(q[gap > 1], 0., atol=3e-12)
    np.testing.assert_allclose(h[gap > 1], 0., atol=3e-12)
    np.testing.assert_allclose((u.T @ h @ u)[gap > 0], 0., atol=3e-12)
    # Marked central subtraction leaves the filtered conjugation unchanged.
    raw, skew = mf.hamiltonian(k, t)
    r, s = expm(.3j*raw), expm(.3j*h)
    np.testing.assert_allclose(r @ skew @ r.conj().T, s @ skew @ s.conj().T, atol=1e-12)


@pytest.mark.parametrize("k,t", [(2, .52), (3, 3**(-.5)), (4, .39), (4, .5)])
def test_polynomial_commutator_has_spectral_bandwidth(k, t):
    u = mf.rank_polar(k, t)
    h, _, _ = mc.square(k, t)
    _, b = mf.hamiltonian(k, t)
    m = np.array([k-len(y) for y in rooks(k)])
    gaps = abs(m[:, None]-m)
    for degree in range(1, k+1):
        f = np.array([-sum(sum((i*t*t)**a for a in range(degree))
                           for i in range(z))/t for z in m])
        truncated = h*(f[:, None]-f)
        np.testing.assert_allclose((u.T @ truncated @ u)[gaps > degree], 0., atol=1e-11)
        for holes in range(1, k+1):
            sector = np.ix_(m == holes-1, m == holes)
            ratio = ((holes-1)*t*t)**degree
            np.testing.assert_allclose(truncated[sector], (1-ratio)*b[sector], atol=1e-11)
