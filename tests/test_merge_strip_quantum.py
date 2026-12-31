"""Independent phase and radial scattering checks for two horizontal strips."""
from math import prod

import numpy as np
import pytest

from experiments import merge_marked as mm, merge_strip_quantum as mq


@pytest.mark.parametrize("d,nu,g", [
    ((3, 2, 0), (6, 3, 1), .16),
    ((5, 5, 2, 1), (5, 5, 4, 2), .25),
    ((6, 4, 3, 0), (8, 5, 3, 2), .09),
    ((1,), (4,), .31),
])
def test_incoming_connection(d, nu, g):
    y, z = mq.incoming_spectra(d, nu)
    gap = len(d)+sum(nu)-sum(d)
    assert sum(y)-sum(z) == gap
    w = np.sqrt([prod(t-v for v in z)/(gap*prod(t-v for v in y if v != t)) for t in y])
    actual = mm.associator(g, -gap*np.outer(w, w), np.diag(y)) @ w
    angle = np.array([mm.connection_angle(g, gap, y, z, t) for t in y])
    np.testing.assert_allclose(actual, abs(actual)*np.exp(1j*angle), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize("p,r,a,d", [
    (2, 2, (4, 1), (1,)),
    (3, 4, (6, 3, 1), (3, 2)),
    (5, 6, (9, 5, 3, 2, 1), (6, 4, 2, 1)),
])
def test_incoming_order(p, r, a, d):
    args = .47, p, r, a, d
    assert mq.incoming(*args) == pytest.approx(mq.incoming(*args, reverse=True), abs=1.e-11)


@pytest.mark.parametrize("p,r,t,g", [
    (3, 4, (9, 7, 5, 4, 2, 1), .062),
    (3, 3, (7, 5, 4, 3, 2), .07),  # missing bottom row, zero-weight dummy
    (2, 2, (5, 3, 2, 1), .18),
])
def test_outgoing_all_first_choices(p, r, t, g):
    rows, z, e, w = mq.residues(p, r, t)
    j = sum(t)-2*p*r
    a, b = (p+r-1)/2, (p+r)/2
    f = np.diag(z)-e
    np.testing.assert_allclose(f @ f, b*b*np.eye(len(rows)), atol=1.e-13)
    np.testing.assert_allclose(e @ w, (a+j)*w, atol=1.e-13)
    entries = mq.outgoing_row(g, p, r, t)
    assert sum(abs(c)**2 for _, c in entries) == pytest.approx(1., abs=1.e-9)
    reference = mq.outgoing(g, p, r, t)
    for row, c in entries:
        assert abs(c) > 1.e-3
        u, ratio = mq.outgoing_step(g, p, r, t, row, c)
        assert ratio*mq.outgoing(g, p, r, u) == pytest.approx(reference, abs=1.e-9)


@pytest.mark.parametrize("p,r,k,g", [
    (1, 2, 2, .2), (2, 1, 3, .31), (2, 2, 2, .35), (2, 1, 3, 2.4),
])
def test_full_radial_integration(p, r, k, g):
    actual, target = mq.compare(g, p, r, k)
    np.testing.assert_allclose(target.T @ target, np.eye(len(target)))
    assert np.linalg.norm(actual.imag, 2) < 2.e-8
    assert np.linalg.norm(actual.conj().T @ actual-np.eye(len(target)), 2) < 2.e-8
    assert np.linalg.norm(actual-target, 2) < 4*np.exp(-np.pi*g)
