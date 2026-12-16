"""Two-sided Hecke normalization, derivative, and near-identity transport."""
from math import cosh, factorial, sin, sinh
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import hecke_barrier as hb  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import add_row, addable_rows  # noqa: E402


@pytest.mark.parametrize("t",[-.32,-.004,0.,.003,.25])
def test_trace_residues(t):
    for n in range(1,11):
        for s in hb.shapes(n):
            ratios = hb.branch_residues(s,t)
            assert abs(sum(ratios.values())-1)<2e-13
            for i in addable_rows(s):
                c = (s+(0,))[i-1]+1-i
                h = hb.trace_weight(add_row(s,i),t)/hb.trace_weight(s,t)
                assert abs(ratios[c]-h)<2e-13


@pytest.mark.parametrize("n",range(2,6))
def test_q_fourier_orthogonal_both_actions_and_braid(n):
    np.testing.assert_allclose(hb.fourier(n,0.),reference(n),atol=1e-14,rtol=0)
    for t in [-.24,.09]:
        f = hb.fourier(n,t)
        eye = np.eye(factorial(n))
        np.testing.assert_allclose(f.T @ f,eye,atol=1e-14,rtol=0)
        for left in (True,False):
            for i in range(n-1):
                x,d = hb.regular(n,i,t,left)
                y = hb.target(n,i,t,left)
                np.testing.assert_allclose(f @ x,y @ f,atol=1e-14,rtol=0)
                np.testing.assert_allclose(x @ x,eye+2*sinh(t)*x,atol=1e-14)
                if i:
                    np.testing.assert_allclose(y @ prev @ y,prev @ y @ prev,atol=1e-14)
                prev = y


@pytest.mark.parametrize("n",range(2,6))
def test_tangent_and_phase_witness(n):
    a = hb.tangent(n)
    np.testing.assert_array_equal(a,-a.T)
    for left in (True,False):
        for i in range(n-1):
            s,d = hb.regular(n,i,0.,left)
            np.testing.assert_array_equal(a @ s-s @ a,d)
            assert np.linalg.norm(a @ d-d @ a,1) <= 2*n-3
    v = hb.witness(n)
    assert abs((v.conj() @ a @ v).imag) >= sin(1)*n**2/36
    f = hb.fourier(n,0.)
    step = 2e-6
    diff = (hb.fourier(n,step)-hb.fourier(n,-step))/(2*step)
    np.testing.assert_allclose(f.T @ diff,a,atol=1e-9,rtol=0)


@pytest.mark.parametrize("n",range(2,6))
def test_second_order_error(n):
    a = hb.tangent(n)
    f = hb.fourier(n,0.)
    for t in [-.3/n**2,.3/n**2]:
        step = expm(t*a)
        actual = f.T @ hb.fourier(n,t)
        assert np.linalg.norm(step-actual,2) <= n**3*t*t
        for left in (True,False):
            for i in range(n-1):
                x,d = hb.regular(n,i,t,left)
                y = hb.target(n,i,t,left)
                shift = sinh(t)*np.eye(len(a))
                defect = (step @ (x-shift) @ step.T - f.T @ (y-shift) @ f)/cosh(t)
                assert np.linalg.norm(defect,2) <= 4*n*t*t


@pytest.mark.parametrize("n",range(2,6))
def test_pullback_without_qft(n):
    f = hb.fourier(n,0.)
    for left in (True,False):
        for i in range(n-1):
            for t in (-.21,.013):
                b = (hb.target(n,i,t,left)-sinh(t)*np.eye(len(f)))/cosh(t)
                np.testing.assert_allclose(hb.young_in_group(n,i,t,left),f.T @ b @ f,
                                           atol=2e-14,rtol=0)


@pytest.mark.parametrize("n,t",[(2,.08),(3,-.023),(3,.035)])
def test_nonlinear_twirl_and_tree_expansion(n,t):
    w = hb.fourier(n,0.).T @ hb.fourier(n,t)
    eye = np.eye(len(w))
    d = w-eye
    twirl = hb.Twirl(n,t)
    np.testing.assert_allclose(w-twirl.project(w),twirl.transfer(w),atol=1e-14,rtol=0)
    np.testing.assert_allclose(d,twirl.transfer(w)-.5*twirl.project(d.T @ d),atol=1e-14,rtol=0)
    np.testing.assert_allclose(twirl.series(12),w,atol=2e-14,rtol=0)


@pytest.mark.parametrize("n",range(2,5))
def test_anchored_double_commutator(n):
    for t in (-.11,.12):
        v = expm(t*hb.tangent(n))
        for left in (True,False):
            for i in range(n-1):
                r = (hb.regular(n,i,t,left)[0]-sinh(t)*np.eye(len(v)))/cosh(t)
                s = hb.regular(n,i,0.,left)[0]
                direct = v @ r @ v.T-s
                np.testing.assert_allclose(hb.anchored_defect(n,i,t,left),
                                           direct,atol=3e-15,rtol=0)


@pytest.mark.parametrize("n,t",[(2,-.18),(3,.14)])
def test_anchored_tree_transport(n,t):
    w = hb.fourier(n,0.).T @ hb.fourier(n,t)
    v = expm(t*hb.tangent(n))
    anchored = hb.Twirl(n,t,anchored=True)
    np.testing.assert_allclose(anchored.series(12) @ v,w,atol=3e-14,rtol=0)
