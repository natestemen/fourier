"""Projection transport, Gaussian filtering and commutator ordering."""
import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_dressing as md


@pytest.mark.parametrize("h,k", [(1, 8), (2, 10), (3, 20), (4, 30)])
def test_extra_rotation_repairs_both_real_lines(h, k):
    r, matrix, target = md.two_letter(1/k, h)
    np.testing.assert_allclose(md.comm(r, matrix), 0., atol=1.e-13)
    np.testing.assert_allclose(matrix @ target, 0., atol=1.e-13)
    np.testing.assert_allclose(r @ target, target @ np.diag([1., -1.]), atol=1.e-13)
    np.testing.assert_allclose(np.linalg.eigvalsh(matrix),
                               [0., 0., 1-1/(k-1), 1+1/(k-1)], atol=1.e-13)
    raw = md.transport(h, k, align_only=True)
    full = md.transport(h, k)
    np.testing.assert_allclose(r @ raw, raw @ np.diag([1., -1.]), atol=2.e-9)
    assert np.linalg.norm(raw-target) > .1
    np.testing.assert_allclose(full, target, atol=1.e-9)


@pytest.mark.parametrize("s", [0., .025, .08])
def test_differentiated_exchange_and_width_kernel(s):
    h = 2
    r, matrix, frame = md.two_letter(s, h)
    step = 1.e-6
    plus = md.two_letter(s+step, h)
    minus = md.two_letter(s-step, h)
    dr = (plus[0]-minus[0])/(2*step)
    dq = (plus[2] @ plus[2].T-minus[2] @ minus[2].T)/(2*step)
    a, b = md.generators(s, h, 64)
    np.testing.assert_allclose(md.comm(a, r), dr, atol=1.e-9)
    np.testing.assert_allclose(md.comm(b, r), 0., atol=1.e-9)
    np.testing.assert_allclose(b+b.T, 0., atol=1.e-13)
    np.testing.assert_allclose(md.comm(a+b, frame @ frame.T), dq, atol=2.e-9)


@pytest.mark.parametrize("cutoff", [8, 16, 32, 64])
def test_one_sided_filter_error_with_unequal_positive_energies(cutoff):
    rng = np.random.default_rng(8)
    u, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    energies = np.array([0., 0., 0., .5, .500001, .87, 1.4])
    v = rng.normal(size=(7, 7))
    d = v+v.T
    b = md.correction(u @ np.diag(energies) @ u.T, d, cutoff, 128)
    exact = -(u.T @ d @ u)[3:, :3]/energies[3:, None]
    error = np.linalg.norm((u.T @ b @ u)[3:, :3]-exact, 2)
    bound = 2*np.exp(-cutoff/8)+np.sqrt(2*cutoff/np.pi)*np.exp(-cutoff/2)
    assert error <= bound*np.linalg.norm(d, 2)


@pytest.mark.parametrize("t", [-2., -.5, 1., 2.25])
def test_time_ordered_commutators_recover_the_true_conjugation(t):
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    h0 = np.diag([0., 1., 1., 2.])
    v = .045*np.kron(x, x)+.025*np.kron(z, x)
    d = np.kron(z, z)+np.kron(x, z)
    assert np.linalg.norm(md.comm(h0, v)) > .1
    terms = md.interaction_terms(h0, v, d, t, order=10)
    u = expm(1j*t*(h0+v))
    expected = u @ d @ u.conj().T
    assert np.linalg.norm(terms[0]-expected) > .01
    np.testing.assert_allclose(terms.sum(axis=0), expected, atol=4.e-12, rtol=0.)
