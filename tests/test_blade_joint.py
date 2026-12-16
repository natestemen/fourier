"""Exact coset and optimal-degree checks for collective subset readout."""
from fractions import Fraction
from itertools import permutations
from math import comb, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from blade_joint import (  # noqa: E402
    coset_matrix, dim, hazards, induced, predicted, spectrum, truncated_read,
)


@pytest.mark.parametrize("m", range(2,8))
def test_sharp_degree_and_last_step_rigidity(m):
    signs = {((m,), (1,)*m), ((1,)*m, (m,))}
    for t in range(m+1):
        for transpose in (False,True):
            eig = spectrum(m,t,transpose)
            assert max(eig.values()) == predicted(m,t,transpose)
            if transpose and t == m-1:
                assert {pair for pair,val in eig.items() if val == 1} == signs
                assert max(val for pair,val in eig.items() if pair not in signs) == Fraction(m,m+1)
            if t == m:
                assert eig[(m,), (m,)] == 1
                assert all(sum(p for _,p in induced(a,b)) == 1 for a,b in eig)


@pytest.mark.parametrize("m", [2,3])
def test_coset_spectrum_directly_from_young_matrix(m):
    for t in range(m):
        for transpose in (False,True):
            proj, signs = coset_matrix(m,t,transpose)
            expected = []
            for (a,b), value in spectrum(m,t,transpose).items():
                expected.extend([float(value)] * (dim(a)*dim(b))**2)
            np.testing.assert_allclose(np.linalg.eigvalsh(proj), sorted(expected), atol=2e-13)
            if transpose and t == m-1:
                np.testing.assert_allclose(proj @ signs, signs, atol=2e-13)
                rest = proj - signs @ signs.T
                assert np.linalg.norm(rest,2) <= m/(m+1)+1e-12


@pytest.mark.parametrize("m",range(3,8))
def test_crossed_interior_hooks_extreme_first_row(m):
    for u in range(2,m):
        a = (u,)+(1,)*(m-u)
        b = (m+1-u,)+(1,)*(u-1)
        p = sum(q for s,q in induced(a,b) if s[0] == m+1)
        assert 0 < p <= Fraction(m,(m+1)*comb(m-1,u-1))


@pytest.mark.parametrize("n",[4,6,8,10,64,512])
def test_reverse_row_probabilities(n):
    for t in {0,1,n//4,n//2-1,n//2}:
        ideal = [(comb(n,j) - (comb(n,j-1) if j else 0))/comb(n,t) for j in range(t+1)]
        np.testing.assert_allclose(hazards(n,t)**2, ideal, atol=1e-16, rtol=2e-13)


@pytest.mark.parametrize("n",[4,6,8])
def test_optimal_joint_read_column_and_residual_state(n):
    rng = np.random.default_rng(84+n)
    group = permutations(range(n)) if n <= 4 else [tuple(rng.permutation(n)) for _ in range(12)]
    for g in group:
        for t in range(n//2+1):
            out, i, proj = truncated_read(g,t)
            q = float(predicted(n//2,t,False))
            np.testing.assert_allclose(out,proj[:,i]/sqrt(q),atol=2e-13)
            assert abs(np.linalg.norm(out)-1) < 1e-12
            assert abs(out[i]-sqrt(q)) < 1e-12
            ideal = np.eye(len(out))[i]
            assert abs(np.linalg.norm(out-ideal)**2-(2-2*sqrt(q))) < 1e-12


@pytest.mark.parametrize("n",[4,6,8,10])
def test_weak_adjacent_levels_and_anchor_estimator(n):
    from blade_joint import adjacent_weight, invariant_lines
    signed, u = invariant_lines(n)
    x = signed.mean(axis=1)
    b = np.array([adjacent_weight(n,j) for j in range(n//2+2)])
    off = np.diag(b[1:-1],1)
    np.testing.assert_allclose(x[:,None]*u,u @ (off+off.T),atol=2e-13)
    for t in range(1,n//2+1):
        two = (u[:,t-1]+u[:,t])**2/2
        np.testing.assert_allclose(two @ signed,b[t],atol=2e-13)
        one = u[:,t]**2
        alpha = b[t]**2+b[t+1]**2
        assert abs(one @ (x*x) - alpha) < 2e-13
        if n%4 == 0:
            m = n//2
            r = signed[:,m:].mean(axis=1)
            c = (m*alpha-1)/(m-1)
            np.testing.assert_allclose((r*one) @ signed[:,:m],(c+alpha)/2,atol=2e-13)
            assert one @ (r*r) <= 1/m+alpha+2e-13
