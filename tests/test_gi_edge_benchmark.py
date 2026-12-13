"""Cross-check edge guessing with both endpoints chosen by the measurement."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_edge_benchmark import (_block, _w_character, edge_benchmark, exact_edge_pgm_lower,
                               exact_one_copy, moment_lower)
from gi_pgm_probe import group_elements, hidden_involutions, regular_matrix, wreath_irreps


@pytest.mark.parametrize("m,p",[(2,Fraction(3,4)),(3,Fraction(5,9)),(4,Fraction(47,128))])
def test_exact_single_copy_against_all_sector_dual(m,p):
    assert exact_one_copy(m) == p
    r = edge_benchmark(m,1,36)
    assert r["dual_success"] == pytest.approx(float(p),abs=1e-9)
    assert r["feasible_success"] == pytest.approx(float(p),abs=2e-6)


@pytest.mark.parametrize("m", [2,3,4])
def test_top_projector_orbit_is_a_physical_one_copy_povm(m):
    hs = hidden_involutions(m)
    oracle = 0.
    for ir in wreath_irreps(m):
        likelihood = [np.eye(ir.degree)+ir.matrix(h) for h in hs]
        scores = [sum(x for h,x in zip(hs,likelihood) if h[0][i] == j+1)/len(hs)
                  for i in range(m) for j in range(m)]
        projectors = []
        for a in scores:
            w,v = np.linalg.eigh(a)
            top = v[:,w > w[-1]-1e-9]
            projectors.append(top@top.T)
        c = m*m*np.trace(projectors[0])/ir.degree
        assert c >= 1-1e-12
        assert np.allclose(sum(projectors), c*np.eye(ir.degree))
        oracle += ir.degree*sum(np.trace(p@a)/c for p,a in zip(projectors,scores))
    assert oracle/(2*len(hs)**2) == pytest.approx(float(exact_one_copy(m)))


@pytest.mark.parametrize("m,t",[(2,1),(2,2),(2,3),(3,1),(3,2),(3,3),(4,1)])
def test_analytic_and_numerical_bounds(m,t):
    r = edge_benchmark(m,t,6)
    assert float(moment_lower(m,t)) <= float(exact_edge_pgm_lower(m,t))+1e-13
    assert float(exact_edge_pgm_lower(m,t)) <= r["edge_pgm"]+1e-11
    assert r["edge_pgm"] <= r["feasible_success"]+1e-11
    assert r["feasible_success"] <= r["dual_success"]+1e-10


def test_two_copy_s3_and_three_copy_s4_beat_every_single_copy_measurement():
    assert exact_edge_pgm_lower(3,2) == Fraction(3405977,5733585) > exact_one_copy(3)
    assert exact_edge_pgm_lower(4,3) > Fraction(41,100) > exact_one_copy(4)
    r = edge_benchmark(3,2,16)
    assert r["feasible_success"] == pytest.approx(.765068676,abs=2e-8)
    assert r["dual_success"]-r["feasible_success"] < 2e-8


@pytest.mark.parametrize("m", [2,3,4])
def test_integer_characters_match_actual_representations(m):
    group = group_elements(m)
    # Traces with at least one representative of every flip parity.
    samples = group[:30]+group[len(group)//2:len(group)//2+30]+group[-30:]
    for ir in wreath_irreps(m):
        for g in samples:
            assert _w_character(ir,g) == pytest.approx(np.trace(ir.matrix(g)),abs=1e-11)


def test_direct_group_basis_edges_vs_fourier_blocks():
    # Dense S2 two-copy entire POVM, with no local irrep decomposition.
    hs = hidden_involutions(2)
    d = len(group_elements(2))
    likelihood = [np.eye(d)+regular_matrix(2,h) for h in hs]
    scores = np.stack([sum(np.kron(l,l) for h,l in zip(hs,likelihood) if h[0][i] == j+1)/2
                       for i in range(2) for j in range(2)])
    ref = _block(scores,3)/d**2
    assert ref[0] == pytest.approx(edge_benchmark(2,2)["edge_pgm"])
    assert ref[1] == pytest.approx(7/8)


@pytest.mark.parametrize("m",[3,4,5,10,37,101])
def test_inverse_polynomial_information_target_not_gate_count(m):
    from math import factorial
    t = factorial(m-1).bit_length()
    assert 2**t - 1 >= factorial(m-1)
    assert moment_lower(m,t) >= Fraction(4,3*m)


def test_guards():
    with pytest.raises(ValueError):
        edge_benchmark(4,5)
    with pytest.raises(ValueError):
        exact_edge_pgm_lower(6,200)
    with pytest.raises(ValueError):
        moment_lower(100,0)
