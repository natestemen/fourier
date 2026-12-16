"""Multivariate same-sign crossed polynomials, including tied contents."""

from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import crossed_pieri as cp  # noqa: E402
from signed_tile import stream_tile, tile_bases  # noqa: E402
from square_recoupling import kernel  # noqa: E402


@pytest.mark.parametrize("r,s,h", [
    ((),(),0), ((3,1),(2,2),3), ((2,1),(3,2),2), ((2,1),(2,),2),
    ((3,2,1),(3,2,1),3), ((4,2),(3,2,1),3), ((4,2),(4,2),4),
    ((5,3,1),(5,3,1),4), ((6,), (5,), 5), ((3,1), (2,1), 1),
])
def test_signs_and_both_determinants(r,s,h):
    ins, outs, u = cp.matrix(r,s,h)
    assert len(ins)
    np.testing.assert_allclose(u, stream_tile(r,s,h,1), atol=5e-14, rtol=0)
    np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=5e-14, rtol=0)
    b = cp.bounds(r,s)[1]
    for (k,_), t in product(ins,outs):
        w,d2,p,m,q = cp.exact_data(r,s,k,t)
        assert w>0 and d2>0
        assert p == cp.subset_poly(m,q) == cp.residue_poly(m,b,t)


@pytest.mark.parametrize("r,s,h", [
    ((2,1),(2,1),2), ((3,1),(2,2),3), ((2,1),(3,2),2),
    ((2,1),(2,),2), ((3,),(3,),3),
])
def test_direct_9j_independent_of_sweep(r,s,h):
    k = sum(s)+h-sum(r)
    src,dest,raw = kernel(r,s,cp.row(h),cp.row(k))
    ins,outs,u = cp.matrix(r,s,h)
    a = [ins.index((v.kappa,sum(v.omega))) for v in src]
    b = [outs.index(v.t) for v in dest]
    np.testing.assert_allclose(raw, u[np.ix_(b,a)], atol=5e-14, rtol=0)


def test_exact_weighted_orthogonality_and_normalization_loss():
    r = (4,2,1)
    h = 4
    ins,outs = tile_bases(r,r,h,1)
    columns = [[cp.exact_data(r,r,k,t) for t in outs] for k,_ in ins]
    for j,left in enumerate(columns):
        for i,right in enumerate(columns):
            assert sum(a[0]*a[1]*a[2]*b[2] for a,b in zip(left,right)) == int(i==j)
        z = sum(w*cp.subset_poly(m,q,absolute=True) for w,_,_,m,q in left)
        assert z == 2**len(left[0][3])
        if len(left[0][3]) == h:
            assert left[0][1] >= 1
    assert any(set(m).intersection(q) for c in columns for _,_,_,m,q in c)


def test_one_active_row_and_long_old_chains():
    # Confluent polynomial differences with full collisions would be singular
    # if one divided by the individual uncancelled factors at tied contents.
    r = (40,)
    for t in ((80,), (40,40), (55,25)):
        m = cp.difference((), r)
        q = cp.difference(r,t)
        assert cp.difference_poly(m,q) == cp.residue_poly(m,r,t)
        if t == (80,):
            assert cp.residue_poly(m,r,t) == 1
        if t == (40,40):
            assert cp.residue_poly(m,r,t) == F(1)


def test_no_conditional_two_factor_sweep_even_up_to_basis_relabeling():
    r = (2,1)
    ins,outs = tile_bases(r,r,5,1)
    z = [[3360*w*d*p*p for k,_ in ins for w,d,p,_,_ in [cp.exact_data(r,r,k,t)]]
         for t in outs]
    pairings = [((0,i), tuple(x for x in (1,2,3) if x!=i)) for i in range(1,4)]
    best = min(max(abs(z[i][k]*z[j][l] - z[i][l]*z[j][k])
                   for (i,j),(k,l) in product(rows,cols))
               for rows,cols in product(pairings,pairings))
    assert best == 574560
    assert F(best,8*3360**2) > F(1,160)
