"""Intertwining on the full descent image and the phase of pivot transport."""

import numpy as np
import pytest

from experiments.colored_jm import content, descent, jm, rectangle_transport, row_transport


@pytest.mark.parametrize("mu,m", [
    ((), 3), ((1,), 3), ((2, 1), 3), ((3, 2, 1), 3),
    ((6, 6, 4, 4, 2, 2), 2), ((4, 4, 2, 2, 2), 3),
    ((8, 8, 8, 7, 7, 5, 5, 3, 3, 3, 3, 3), 2),
])
def test_intertwines_both_jm_families(mu, m):
    paths, rows, W = descent(mu, m)
    assert W.shape == (len(rows), len(paths))
    np.testing.assert_allclose(W.T @ W, np.eye(len(paths)), atol=2e-13, rtol=0)
    for side in 'VH':
        for i in range(m):
            D = [content(p[-1-i], p[-2-i]) if side == 'V'
                 else content(p[i], p[i+1]) for p in paths]
            J = jm(mu, m, i, side)
            np.testing.assert_allclose(J, J.T, atol=2e-13, rtol=0)
            np.testing.assert_allclose(J @ W, W*D, atol=2e-13, rtol=0)


@pytest.mark.parametrize("mu,rho", [
    ((2, 1), ()), ((3, 2, 1), (2, 1)), ((4, 3, 2, 1), (3, 2, 1)),
    ((4, 4, 2, 2, 2), (4, 3, 2, 2, 1)), ((7, 7, 7, 4, 3), (7, 7, 6, 3, 2)),
])
def test_polar_transport_with_phases(mu, rho):
    defect, scaled = row_transport(mu, rho)
    assert scaled.shape[1] > 0
    np.testing.assert_allclose(defect, scaled, atol=2e-13, rtol=0)


@pytest.mark.parametrize("mu,rho", [
    ((1,), ()), ((2, 1), (1,)), ((4, 3, 2, 1), (3, 3, 2)),
    ((7, 7, 7, 4, 3), (7, 7, 6, 3, 2)),
])
def test_complete_row_from_two_frames(mu, rho):
    a, r = mu[0], len(mu)
    right, U = row_transport(mu, rho, (2*a+r, r), lambda x: 2*x >= a-r)
    bottom, _ = row_transport(mu, rho, (a, a+2*r), lambda x: 2*x < a-r)
    B = right+bottom
    np.testing.assert_allclose(2*B, U, atol=2e-13, rtol=0)
    np.testing.assert_allclose(3*B-4*B @ B.T @ B, U, atol=3e-13, rtol=0)


@pytest.mark.parametrize("mu,rho,p,frame", [
    ((3, 2, 1), (2, 1), 2, None),
    ((3, 2, 1), (3, 2), 2, (5, 5)),
    ((4, 3, 2, 1), (4, 3, 2, 1), 3, (6, 6)),
    ((3, 2, 1), (3, 2, 1), 3, None),
])
def test_rectangle_by_two_interval_products(mu, rho, p, frame):
    for d in range(p+1):
        block, scaled = rectangle_transport(mu, rho, p, d, frame)
        assert block.size
        np.testing.assert_allclose(block, scaled, atol=6e-13, rtol=0)
