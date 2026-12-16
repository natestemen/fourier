"""Two nonrectangular margins on each side, including the central seam."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import mark_companion as mc  # noqa: E402
import square_recoupling as sr  # noqa: E402
from mark_cleanup import canonical  # noqa: E402


@pytest.mark.parametrize("p,r,k", [(1,3,4),(2,1,4),(2,2,4),(3,1,4),(3,2,3)])
def test_all_totals(p,r,k):
    seen = set()
    for t in sr.shapes(2*p*r+k):
        info = mc.ends(p,r,t)
        if info is None:
            continue
        gamma,mu,seam = info
        seen.add(seam)
        d = mc.model(p,r,t)
        assert len(d.top) == len(sr.words(mu,gamma))
        sv = np.linalg.svd(d.local,compute_uv=False)
        assert sv.min() >= 1/np.sqrt(8*(k+1))-1e-11
        assert sv.max() <= 1+1e-11
        if seam:
            np.testing.assert_allclose(sv,1,atol=1e-12)
        expected = min(d.top)
        for w in d.paths:
            c = r-p
            assert w.count(c) == int(seam)
            top = tuple(2*c-x for x in w[::-1] if x<c)+tuple(x for x in w if x>c)
            assert canonical(top) + ((c,) if seam else ()) == expected
        for g in mc.main_generators(p,r,t):
            np.testing.assert_allclose(g @ g,np.eye(len(g)),atol=2e-12,rtol=0)
    assert seen == {True,False}


@pytest.mark.parametrize("p,r,k", [(1,3,3),(2,1,3),(2,2,2),(3,1,3)])
def test_direct_permutation_projector(p,r,k):
    for t in sr.shapes(2*p*r+k):
        if mc.ends(p,r,t) is None:
            continue
        d = mc.model(p,r,t)
        np.testing.assert_allclose(mc.dense_projector(p,r,t),d.frame @ d.frame.T,
                                   atol=4e-13,rtol=0)


@pytest.mark.parametrize("p,r,k", [(2,1,4),(2,2,3),(3,1,4)])
def test_multiplicity_for_each_mark_type(p,r,k):
    companion = (r+1,)+(r,)*(p-1)
    for t in sr.shapes(2*p*r+k):
        for a in sr.shapes(k-1):
            if len(a) > p:
                continue
            main = tuple(r+x for x in a)+(r,)*(p-len(a))
            expected = len(sr.subduction(main,companion,t))
            if mc.ends(p,r,t) is None:
                assert expected == 0
                continue
            n = len(mc.model(p,r,t).top)
            proj = np.eye(n)
            jm = np.zeros_like(proj)
            for s,u in zip(mc.main_generators(p,r,t),sr._paths((),a)[0][1][1:],strict=True):
                jm = s @ jm @ s+s
                eig,v = np.linalg.eigh(jm)
                b = v[:,abs(eig-u)<1e-7]
                proj = proj @ b @ b.T
            assert abs(np.trace(proj)-expected)<1e-10
