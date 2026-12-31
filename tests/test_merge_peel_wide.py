"""Small-matrix comparisons for the first-row twirl and the two carrier seeds."""

import numpy as np
import pytest

from experiments import merge_angular as ma, merge_peel as mp, merge_peel_wide as pw
from experiments import square_recoupling as sr


@pytest.mark.parametrize("shape", [(2, 1), (3, 1), (2, 2), (2, 1, 1)])
def test_final_real_twirl(shape):
    actual, weight = pw.twirl(shape)
    assert .95 <= weight <= 1
    np.testing.assert_allclose(actual, weight*np.eye(sr.dim(shape)**2), atol=2e-12)


@pytest.mark.parametrize("shape", [(3,), (4, 1), (3, 2, 1), (2, 2, 1), (3, 1, 1)])
def test_induced_top_first_seed(shape):
    actual, expected = pw.induced_seed(shape)
    scale = np.sqrt(mp.normalize(shape))
    sign = np.sign(np.trace(expected.T @ actual))
    np.testing.assert_allclose(actual*scale, sign*expected, atol=2e-12)


@pytest.mark.parametrize("old,alpha,beta", [
    ((), (3,), (3,)), ((2, 1), (2, 1), (2, 1)),
    ((2, 1), (3, 1), (2, 2)), ((2, 1), (3, 1, 1), (4, 1)),
    ((2, 1, 1), (3, 1, 1), (2, 2, 1)),
])
def test_split_erase_internal_seed_and_join(old, alpha, beta):
    k = sum(alpha)
    i, j = sr.dim(alpha)-1, sr.dim(beta)-1
    left = pw.active_index(old, alpha, i)
    right = pw.active_index(old, beta, j)
    for block in (left, right):
        for matrix in block.values():
            np.testing.assert_allclose(matrix[:, 1:], 0, atol=2e-12)
    expected = ma.carrier(k, old, alpha, beta)[:, i*sr.dim(beta)+j]
    np.testing.assert_allclose(pw.join(k, old, left, right), expected, atol=2e-12)


@pytest.mark.parametrize("shape", [(3,), (3, 1), (3, 1, 1), (3, 2, 1), (2, 2, 1)])
def test_lower_carrier_stays_physical(shape):
    common = None
    for actual, expected in pw.partial_reset(shape):
        if common is None:
            common = np.sign(np.vdot(expected, actual))
            assert abs(common) == 1
        np.testing.assert_allclose(actual, common*expected, atol=2e-12)


@pytest.mark.parametrize("alpha,beta", [
    ((1,), (3,)), ((2,), (3,)), ((3, 1), (3, 2)), ((2, 2), (4, 1)),
    ((4, 2, 1), (5, 3, 1)), ((6, 2), (3, 2, 1)),
])
def test_asymmetric_connection(alpha, beta):
    actual, pred = pw.rectangular_connection(alpha, beta, 11.4)
    np.testing.assert_allclose(actual, pred, atol=2e-12)


@pytest.mark.parametrize("eta,rho,h,b", [
    ((1,), (), 2, 3), ((1,), (1,), 1, 3), ((2,), (1,), 2, 3),
    ((1, 1), (1,), 2, 3), ((2, 1), (1, 1), 1, 3), ((2, 1), (2,), 1, 3),
])
def test_nested_rectangular_projectors_and_sign(eta, rho, h, b):
    pa, pb, finite, limit = pw.incoming_frames(eta, rho, h, b)
    np.testing.assert_allclose(pa @ pb, pb @ pa, atol=2e-12)
    np.testing.assert_allclose(pa @ pb @ finite, finite, atol=2e-12)
    n = finite.shape[1]
    for frame in finite, limit:
        np.testing.assert_allclose(frame.T @ frame, np.eye(n), atol=2e-12)
    overlap = limit.T @ finite
    assert overlap[0, 0] > 0
    np.testing.assert_allclose(overlap, overlap[0, 0]*np.eye(n), atol=2e-12)


@pytest.mark.parametrize("r,l,h", [(2, 1, 2), (2, 2, 1), (3, 2, 2)])
def test_connected_angular_transport(r, l, h):
    b = 7.5
    step = .0001
    _, rank, active, va, vb = pw.nested_widths(r, l, h, b)

    def intersection(t):
        _, _, _, a, v = pw.nested_widths(r, l, h, t)
        cols = a.T @ v[:, active == l]
        cols[rank != r] = 0
        return cols @ cols.T, v

    p, _ = intersection(b)
    up, vp = intersection(b+step)
    down, vm = intersection(b-step)
    g = va.T @ ((vp-vm)/(2*step)) @ vb.T @ va
    gen = g*(rank[:, None] == rank)
    np.testing.assert_allclose((up-down)/(2*step), gen @ p-p @ gen, atol=2e-9)
