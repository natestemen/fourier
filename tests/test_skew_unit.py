"""Check both tableau orientations and all copy sums in the clustered skew circuit."""
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from skew_unit import (  # noqa: E402
    clusters, frames, legal_orders, matrix_unit_block, reciprocity, split_inverse,
)
from streaming_induction import partitions  # noqa: E402
from strip_lift import representation  # noqa: E402


CASES = [
    ((0,0),),
    ((0,0),(0,1),(0,2)),
    ((0,2),(1,1),(2,0)),
    ((0,400),(1,200),(2,0)),
    ((0,500),(0,501),(1,2),(2,2)),
    ((0,600),(0,601),(1,599),(2,1),(3,1)),
]


@pytest.mark.parametrize("cells",CASES)
def test_polar_and_induced_action(cells):
    d,b,u,sv,tau,stable = frames(cells)
    assert sv.min()>=7/8-1e-14
    np.testing.assert_allclose(u.T @ u,np.eye(len(u)),atol=3e-14,rtol=0)
    assert len(d)*len(next(iter(tau.values()))) == len(tau)*len(stable)
    for g in d:
        assert np.linalg.norm(d[g]-b[g],ord=2)<=1/8+1e-14
        np.testing.assert_allclose(d[g] @ u,u @ b[g],atol=3e-14,rtol=0)
        # The stable coset action must agree even for odd internal permutations.
        for col,(s,a) in enumerate(stable):
            gs = tuple(g[i-1] for i in s)
            order = sorted(gs,key=lambda i:i)
            assert order==list(range(1,len(cells)+1))
            dest = next(t for t,_ in stable if tuple(t.index(i)+1 for i in gs) in tau)
            h = tuple(dest.index(i)+1 for i in gs)
            out = [tau[h][v,a] if t==dest else 0. for t,v in stable]
            np.testing.assert_allclose(b[g][:,col],out,atol=2e-14,rtol=0)


@pytest.mark.parametrize("cells",CASES)
def test_invariant_projection_handedness_and_matrix_units(cells):
    d,b,u,_,tau,stable = frames(cells)
    for part in partitions(len(cells)):
        alpha = tuple(part)
        j,pi = reciprocity(alpha,tau,stable)
        copies = round(np.trace(pi))
        np.testing.assert_allclose(pi @ pi,pi,atol=2e-14,rtol=0)
        full = (j @ pi).transpose(1,0,2).reshape(len(stable),-1)
        np.testing.assert_allclose(full.T @ full,np.kron(np.eye(len(j)),pi),
                                   atol=3e-14,rtol=0)
        for h in tau:
            split = split_inverse(alpha,tau,stable,h)
            np.testing.assert_allclose(split @ pi,(j @ pi)/sqrt(len(tau)),
                                       atol=2e-14,rtol=0)
        for g in b:
            np.testing.assert_allclose(b[g] @ full,
                                       full @ np.kron(representation(alpha,g),np.eye(len(pi))),
                                       atol=3e-14,rtol=0)
        expected,success = matrix_unit_block(alpha,d,u,tau,stable)
        np.testing.assert_allclose(success,expected/sqrt(len(pi)),atol=3e-14,rtol=0)
        norm_sq = np.sum(success**2,axis=(2,3))
        np.testing.assert_allclose(norm_sq,copies/len(pi),atol=3e-14,rtol=0)
        if cells==CASES[2] and alpha==(2,1):
            assert copies==2
        if cells==CASES[1] and alpha==(2,1):
            assert copies==0


def test_order_independent_coordinates_and_signs():
    cells = CASES[4]
    flipped = cells[::-1]
    assert clusters(cells)==clusters(flipped)[::-1]
    old,new = legal_orders(cells),legal_orders(flipped)
    order = [new.index(tuple(len(cells)-1-i for i in w)) for w in old]
    d,_,u,_,tau,stable = frames(cells)
    f,_,v,_,rho,changed = frames(flipped)
    for part in partitions(len(cells)):
        _,a = matrix_unit_block(tuple(part),d,u,tau,stable)
        _,b = matrix_unit_block(tuple(part),f,v,rho,changed)
        np.testing.assert_allclose(a,b[:,:,order,:][:,:,:,order],atol=3e-14,rtol=0)
