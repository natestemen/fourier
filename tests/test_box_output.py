"""Two independent polynomial flags for a marked pair, signed checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from box_output import (compare_young, collision, haar_flag, reverse_flag,
                        _lead, _factor, _basis, outgoing)  # noqa: E402


@pytest.mark.parametrize("p,r",[(1,3),(2,1),(3,1),(2,2),(4,1)])
def test_both_flags_against_all_young_entries(p,r):
    assert compare_young(p,r) < 5e-12
    assert compare_young(p,r,reverse=True) < 5e-12


@pytest.mark.parametrize("p,r",[(2,4),(3,2),(4,1),(3,3)])
def test_flag_rank_triangularity_and_schur_multiplier(p,r):
    a,c,j,q = haar_flag(p,r)
    n = p+r-1
    _,_,_,v = reverse_flag(p,r)
    np.testing.assert_allclose(q,v,atol=2e-9,rtol=0)
    e = j*np.array([_lead(m,y) for m,y in a])[:,None]
    assert np.linalg.norm(np.tril(e.T @ v,-1)) < 1e-11
    assert np.min(np.diag(e.T @ v)) > 0
    np.testing.assert_allclose(v.T@v,np.eye(len(c)),atol=1e-12,rtol=0)
    assert np.linalg.norm(collision(p,r)@v)<1e-10
    for i,(x,m) in enumerate(c):
        for k,(b,y) in enumerate(a):
            if abs(v[k,i])>1e-10:
                assert _factor(n,m,tuple(z for z in x if z!=m)) <= _factor(n,b,y)*(1+1e-12)
    _,_,_,sf = _basis(p,r)
    sg = outgoing(p,r,reverse=True)[2]
    np.testing.assert_allclose(np.linalg.svd(sg,compute_uv=False),
                               np.linalg.svd(sf,compute_uv=False),atol=2e-12,rtol=0)
