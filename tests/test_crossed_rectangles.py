"""Signed rectangular identifications independent of the polynomial evaluations."""
from itertools import product
from math import comb, prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from crossed_rectangles import Rectangles  # noqa: E402
from hahn_circuit import exterior, spin_cascade  # noqa: E402


def test_common_heights_exhaustive_small_signed_kernels():
    checked = 0
    for p in range(2, 5):
        for width in range(1, 9//p+1):
            for r, s in product(range(width+1), repeat=2):
                case = Rectangles(r, s, width-s, width-r, p)
                assert case.compare_young() < 1e-13
                checked += 1
    assert checked == 96


def test_extra_height_including_all_small_positive_margins():
    checked = 0
    for p in range(1,5):
        for q in range(p+1,9):
            for r in range(1,9//p+1):
                for b in range(1,(9-p*r)//q+1):
                    case = Rectangles(r, r, b, b, p, q-p)
                    assert case.compare_young() < 2e-12
                    checked += 1
    assert checked > 30


@pytest.mark.parametrize("case", [
    Rectangles(5,5,5,5,2), Rectangles(4,3,5,4,3), Rectangles(3,4,4,5,3),
    Rectangles(5,4,3,2,3), Rectangles(4,5,2,3,3), Rectangles(2,1,2,1,4),
    Rectangles(4,4,5,5,3,2), Rectangles(4,4,2,2,3,4),
    Rectangles(0,1,1,2,2), Rectangles(1,1,0,0,2,1),
])
def test_alternants_and_discrete_exterior_map(case):
    subsets = tuple(case.subsets())
    assert len(subsets) == case.dimension
    for sites in subsets:
        assert case.input_modes(case.incoming(sites)[0]) == sites
        assert case.output_modes(case.outgoing(sites)) == sites
    # No subduction or CG coefficient is used in the two radial evaluations.
    for points in (np.linspace(.14,.84,case.p), np.linspace(.88,.27,case.p)**2):
        assert case.radial_error(points) < 2e-12
    k = case.matrix()
    np.testing.assert_allclose(k.T @ k, np.eye(case.dimension), atol=3e-13)
    # Direct multivariate weight. The ground row has a Vandermonde squared.
    w = case.lattice.weights()
    prob = np.array([prod(w[i] for i in t) * prod((i-j)**2 for i in t for j in t if i>j)
                     for t in subsets], dtype=float)
    assert np.min(k[0]) > 0
    np.testing.assert_allclose(k[0]**2, prob/prob.sum(), atol=1e-13)


def test_degenerate_quadratic_eigenvalues_do_not_identify_channels():
    case = Rectangles(5,5,5,5,2)
    n = case.lattice.n
    u, v = (0,6), (1,3)
    def spectrum(y):
        return sum((n-t)*(n-t+1) for t in y)
    assert spectrum(u) == spectrum(v) == 42
    subsets = tuple(case.subsets())
    mat = case.matrix()
    swapped = mat.copy()
    i,j = subsets.index(u), subsets.index(v)
    swapped[[i,j],:] = mat[[j,i],:]
    np.testing.assert_allclose(swapped.T @ swapped, np.eye(len(mat)), atol=3e-13)
    angles = np.array([.16,.91])
    g = case.radial_rows(angles)
    f = case.radial_columns(angles)
    # Compare the affected subspace, since other modes may dominate the norm.
    assert np.linalg.norm((mat @ f-g)[[i,j]]) < 1e-11*np.linalg.norm(g[[i,j]])
    assert np.linalg.norm((swapped @ f-g)[[i,j]]) > .01*np.linalg.norm(g[[i,j]])


def test_spin_cascade_end_to_end_in_wedge_and_phase_controls():
    for case in [Rectangles(2,2,2,2,2), Rectangles(2,1,2,1,2), Rectangles(2,2,1,1,2,1)]:
        u, err = spin_cascade(case.lattice, bits=18)
        gate = exterior(u,case.p)
        assert np.linalg.norm(gate-case.matrix(), ord=2) <= case.p*err+2e-13
        assert err < 2e-5
        assert abs(gate-case.matrix()).max() < 5e-5
        assert np.linalg.norm(abs(case.matrix())-case.matrix()) > 1


def test_large_blocks_can_be_encoded_without_enumerating_subsets():
    for p in (8, 32, 1024):
        case = Rectangles(p,p,p,p,p)
        assert case.dimension == comb(2*p,p)
        for sites in (tuple(range(p)), tuple(range(p,2*p)), tuple(range(0,2*p,2))):
            assert case.input_modes(case.incoming(sites)[0]) == sites
            assert case.output_modes(case.outgoing(sites)) == sites
    for args in [(2,3,2,2,2), (1,2,2,3,1,1)]:
        with pytest.raises(ValueError):
            Rectangles(*args)
