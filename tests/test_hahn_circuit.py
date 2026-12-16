"""Check the one-particle circuit, workspace erasure and exterior conventions."""
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from hahn_circuit import Lattice, exterior, hahn_matrix, spin_cascade  # noqa: E402
from square_recoupling import kernel  # noqa: E402


def test_all_one_row_crossed_kernels_through_eight_letters():
    checked = 0
    for total in range(9):
        for r, s in product(range(total+1), repeat=2):
            a, b = total-s, total-r
            params = Lattice(r, s, a, b)
            rows = [(t,) if t else () for t in (r, s, a, b)]
            ins, outs, physical = kernel(*rows)
            ix = [sum(v.kappa)-params.shift for v in ins]
            iy = [t.t[1] if len(t.t)>1 else 0 for t in outs]
            actual = hahn_matrix(params)[np.ix_(iy,ix)]
            np.testing.assert_allclose(actual, physical, atol=3e-13, rtol=0.)
            checked += 1
    assert checked == 285


@pytest.mark.parametrize("params", [
    Lattice(0,0,0,0), Lattice(1,0,2,1), Lattice(3,3,3,3),
    Lattice(5,4,3,2,3), Lattice(2,4,5,7,2), Lattice(3,1,2,0,5),
    Lattice(19,3,19,3,4), Lattice(4,2,25,23,4), Lattice(1,1,1,1,8),
    Lattice(2003, 2004, 3, 4, 3),
])
def test_parameter_registers_sign_leading_rows_and_decoder(params):
    n = params.n
    h = hahn_matrix(params)
    weights = params.weights()
    assert sum(weights) == comb(params.r+params.b+2*(params.p-1), params.s+params.p-1)
    np.testing.assert_allclose(h[0]**2, [q/sum(weights) for q in weights], atol=3e-14)
    assert np.all(h[:,-1] > 0)
    np.testing.assert_allclose(h.T @ h, np.eye(n+1), atol=3e-14, rtol=0.)
    assert np.linalg.det(h) == pytest.approx(1.)
    # Each successive signed row divided by the ground state is degree y.
    for y, v in enumerate(h/h[0]):
        assert np.diff(v, n=y)[0] > 0
        np.testing.assert_allclose(np.diff(v, n=y+1), 0, atol=np.max(abs(v))*1e-10)
    actual, err = spin_cascade(params)
    assert err < 2e-13
    np.testing.assert_allclose(h, actual, atol=3e-14)
    for bits in (7, 17, 25):
        _, err = spin_cascade(params, bits)
        assert err <= 3*n*2**(-bits-1) + 1e-13


def test_exterior_and_complement_parity_all_degrees():
    for p in range(1,8):
        w = 7-p
        pars = Lattice(w+2, w, w+3, w+1, p)
        h = hahn_matrix(pars)
        full = exterior(h,p)
        holes = exterior(h,w)
        i = tuple(combinations(range(7), p))
        j = tuple(combinations(range(7), w))
        complement = [j.index(tuple(t for t in range(7) if t not in x)) for x in i]
        phase = [(-1)**sum(x) for x in i]
        predicted = holes[np.ix_(complement,complement)]*np.outer(phase, phase)
        np.testing.assert_allclose(full, predicted, atol=3e-14)
        np.testing.assert_allclose(full.T @ full, np.eye(len(full)), atol=3e-14)
        assert min(w,p)*len(h) <= 2*w*p


def test_invalid_margins():
    with pytest.raises(ValueError):
        Lattice(4, 2, 3, 2)
    with pytest.raises(ValueError):
        Lattice(0, 0, 0, 0, 0)
