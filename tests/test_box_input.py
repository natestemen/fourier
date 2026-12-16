"""Circuit and integrated-norm inequalities for the incoming one-mark lift."""
from math import exp, log, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from box_closure import residual_lift  # noqa: E402
from box_input import (endpoint_expectation, geometric_overlap,  # noqa: E402
                       helmert_sweep, projected, variance_bound)


def test_helmert_extension_is_orthogonal():
    for n in (0,1,5,14,37):
        for m in range(n+1):
            u = helmert_sweep(n,m)
            np.testing.assert_allclose(u.T @ u,np.eye(n+1),atol=2e-14)
            for j in range(n+1):
                if j not in (m,m+1):
                    assert abs(sum(u[:,j]))<2e-14


@pytest.mark.parametrize("p,r",[(1,5),(2,1),(2,4),(3,2),(4,2),(4,4)])
def test_wedge_erase_and_overlap(p,r):
    n = p+r-1
    rows,src,_,s = residual_lift(r,p)
    a,b,m = projected(n,p)
    assert rows==a and src==b
    np.testing.assert_allclose(s,sqrt(n+1)*m,atol=3e-14)
    sv = np.linalg.svd(m,compute_uv=False)
    assert sv[-1] >= 1/sqrt((n+1)*variance_bound(n))
    assert sv[0] <= 1/sqrt(n+1)+1e-13


def test_gamma_endpoint_envelopes():
    for n in (1,2,3,7,11,30,100,1024):
        for x in range(n+1):
            assert 0<endpoint_expectation(n,x)<=8/(n+1)


def test_last_increment_antisymmetrization():
    for n in (2,3,9,15):
        for t in (.001,.5,.9,1.,2.1,70):
            x = np.arange(1,n+1)
            y = n+1-x
            g = np.diag(x*x+t*t*y*y)
            off = np.diag(t*x[:-1]*y[1:],1)
            g += off+off.T
            r = np.diag((1+t)*(x+t*y))
            h = g+r
            trace = np.trace(np.linalg.solve(h,r))
            loss = np.linalg.slogdet(h)[1]-np.linalg.slogdet(g)[1]
            assert 0<=trace<=loss+1e-12<=log(2*(n+1))+2e-12


def test_geometric_product_states():
    for grid in (.125,.25,.5):
        length = 128
        state = np.ones(1)
        for i in range(7):
            t = exp(-grid*2**i)
            state = np.kron(np.array([1,t])/sqrt(1+t*t),state)
        for d in range(length+1):
            val = state[:length-d] @ state[d:]
            assert abs(val-geometric_overlap(grid,length,d))<1e-14
            assert abs(val-exp(-grid*d)) <= 3*exp(-grid*length)+1e-14
