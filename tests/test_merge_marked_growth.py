"""Independent checks on matching the two physical fork evolutions."""
import numpy as np
import pytest

from experiments import merge_marked_growth as mg, merge_strip_quantum as mq
from experiments import merge_marked as mm, mark_transport as mt, square_recoupling as sr


@pytest.mark.parametrize("p,r,t,g", [
    (2, 2, (5, 4, 2), .14), (3, 2, (5, 4, 3, 2, 1), .19),
    (2, 1, (4, 2, 1), .25), (2, 2, (4, 3, 2, 1), .65),
])
def test_intrinsic_symmetry_and_independent_scalar(p, r, t, g):
    a, d = mt.endpoints(p, r, t)
    rect, transfer = mg.transfer(p, r, t, g)
    data = mt.model(p, r, t)
    ops = sr.generators(d, a)
    for swap, top in zip(data.swaps, ops, strict=True):
        np.testing.assert_allclose(swap @ transfer, transfer @ top, atol=2e-10, rtol=0)
    # Extract the symmetric line and compare its squared phase with the
    # rank-one incoming and strip-Gram outgoing formulas, even at finite g.
    values, vectors = np.linalg.eigh(sum(ops))
    assert abs(values[-1]-len(ops)) < 1e-10
    b = transfer @ vectors[:, -1]
    ratio = mm.rectangle_pair(g, p, r, rect)/mg.incoming_ratio(p, r, a, d, (len(ops)+1,), g)
    phase = (b @ b)/np.vdot(b, b)*ratio
    expected = mq.outgoing(g, p, r, t)/mq.incoming(g, p, r, a, d)
    assert phase == pytest.approx(expected, rel=0, abs=5e-10)


@pytest.mark.parametrize("g,p,r,d,i,j", [
    (.24, 3, 3, (3, 2, 1), 0, 2), (.31, 3, 3, (3, 2, 1), 2, 0),
    (.45, 2, 4, (4, 0), 0, 1), (.41, 4, 6, (5, 3, 3, 0), 1, 2),
    (.13, 4, 6, (5, 3, 3, 0), 3, 1),
])
def test_vertical_incoming_ratio(g, p, r, d, i, j):
    # Vertical Pieri forces a rank-one connection with gap p+1-step.
    def step(nu, row):
        idx = sum(nu)-sum(d)
        y = [v-h for h, v in enumerate(nu) if v == d[h] and (h == 0 or v < nu[h-1])]
        z = [v-h-1 for h, v in enumerate(d) if v == nu[h] and (h+1 == p or v > d[h+1])]
        t = nu[row]-row
        q = mm.connection_angle(g, p-idx, y, z, t)
        edge = mm.edge(g, (r+1,)*idx+(r,)*(p-idx), r-idx)
        return edge*np.exp(1j*q)/mm.edge(g, nu, t)

    nu = list(d)
    nu[i] += 1
    a = nu.copy()
    a[j] += 1
    small = mg.mc.skew_fork(mt._trim(d), mt._trim(a), g)
    swap, = sr.generators(mt._trim(d), mt._trim(a))
    _, vec = np.linalg.eigh(swap)
    col = sr.words(mt._trim(d), mt._trim(a)).index((i+1, j+1))
    scalar = vec[:, 0] @ small[:, col]
    trial = mg.incoming_ratio(p, r, a, d, (1, 1), g)*(scalar/abs(scalar))**2
    actual = mm.complement(g, p, r, d)*(step(d, i)*step(nu, j))**2
    assert trial == pytest.approx(actual, rel=0, abs=2e-10)


@pytest.mark.parametrize("p,r,k", [(2, 1, 2), (3, 3, 3), (3, 3, 4), (3, 3, 5), (4, 2, 4)])
def test_incoming_switch_and_outgoing_evacuation(p, r, k):
    from experiments import merge_diagrams as md
    from experiments.box_channels import _inside, _trim
    from experiments.merge_crystal import lr_rows, row_reading
    rect = row_reading((r,)*p)
    for d in _inside(p, r):
        for a in _inside(p, r+k):
            if sum(a)-sum(d) != k or any(x > y for x, y in zip(d, a, strict=True)):
                continue
            for theta in sr.shapes(k):
                if len(theta) > p:
                    continue
                for rows in lr_rows(_trim(d), theta, _trim(a)):
                    comp = md.companion(p, theta, rows)
                    grid = md.formula(p, r, a, d, comp, comp)
                    np.testing.assert_array_equal(mg.switched_boundary(p, r, d, rows),
                                                  grid[0, :, :p])
                    suffix = tuple(i+1 for u in range(1, p+1) for i in reversed(range(2*p))
                                   for _ in range(grid[u, p, i]-grid[u-1, p, i]))
                    pref = mg.evacuation(rect+row_reading(theta))
                    assert mg.evacuation(pref+suffix, k) == rows


@pytest.mark.parametrize("r,eta,g,limit", [
    (1, (2, 1), .21, .85), (1, (2, 1), 1.2, .034),
    (1, (2, 1), 3.1, 9e-5), (2, (3,), .21, .71),
])
def test_full_radial_phases_for_a_nonhorizontal_mark(r, eta, g, limit):
    actual, predicted = mg.radial_check(2, r, (2, 1), eta, g)
    overlap = actual*predicted.conj()
    assert np.max(abs(overlap.imag)) < 1e-8
    assert np.min(overlap.sum(axis=0).real) > .5
    assert np.linalg.norm(actual-predicted, 2) < limit
