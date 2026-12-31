"""Rational certificate on the first repeated shape of the balanced cell."""
import sympy as sp

from experiments.merge_algebra import active_pair, commutator_rank, physical_operators


def test_dark_lines():
    h, k = physical_operators()
    for sign in (-1, 1):
        assert (h-sign*sp.eye(10)).col_join(k).rank() == 9
    assert commutator_rank(h, k) == 37


def test_active_symplectic_algebra():
    a, b = active_pair()
    v = sp.Matrix([9, 18, 9])/4
    c = sp.Matrix([[1, 6, 9], [3, -6, 3], [9, 6, 1]])/4
    assert b[0,1:4] == b[-1,4:7] == v.T
    assert b[1:4,0] == b[4:7,-1] == sp.ones(3, 1)
    assert b[1:4,4:7] == b[4:7,1:4] == c
    form = sp.zeros(8)
    form[0,7] = -4
    form[1:4,4:7] = sp.diag(9, 18, 9)[:,::-1]
    form -= form.T
    assert form.det() != 0
    for generator in (a, b):
        assert generator.T*form + form*generator == sp.zeros(8)
    assert commutator_rank(a, b) == 36


def test_endpoint_spectrum_and_linear_response():
    import numpy as np
    from experiments.frame_geometric import radial

    h, k = active_pair()
    off = k-sp.diag(*k.diagonal())
    poly = off.charpoly()
    z = poly.gen
    assert sp.expand(poly.as_expr()-(z*z-9)*(z*z-4)*((z*z-3)**2-16*z*z)) == 0

    # Recover the normalized frame before integrating in both directions.
    weights = np.sqrt([1, 9/4, 9/2, 9/4, 9/4, 9/2, 9/4, 1])
    center = np.array(k, dtype=float)*weights[:, None]/weights[None, :]
    np.testing.assert_allclose(center, center.T, atol=1.e-15)
    hits = (np.diag(np.array(h, dtype=float))+3)/2
    delta = hits[:, None]-hits[None, :]
    predicted = 1j*(-np.euler_gamma+1j*np.pi/2*np.sign(delta))*center*(delta != 0)
    g = 5.e-5
    slope = (radial(hits, g*center)-radial(hits, -g*center))/(2*g)
    assert np.linalg.norm(slope-predicted, 2) < 1.e-6
