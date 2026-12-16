"""Independent skew tests for the auxiliary two-rectangle path model."""
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import mark_transport as mt  # noqa: E402
import square_recoupling as sr  # noqa: E402


def _line_signs(ancestors,first):
    """Find one sign per rectangle line, verifying every diamond edge."""
    graph = {nu:[] for nu in ancestors}
    for i,j in zip(*np.where(np.triu(abs(first),1)>1e-8),strict=True):
        a,b = ancestors[i],ancestors[j]
        s = np.sign(first[i,j])
        graph[a].append((b,s))
        graph[b].append((a,s))
    signs = {}
    for a in graph:
        if a in signs:
            continue
        signs[a] = 1
        todo = [a]
        while todo:
            u = todo.pop()
            for v,s in graph[u]:
                if v not in signs:
                    signs[v] = signs[u]*s
                    todo.append(v)
                assert signs[v] == signs[u]*s
    return np.array([signs[nu] for nu in ancestors])


@pytest.mark.parametrize("p,r,t",[(2,2,(4,3,2,1)),(2,1,(3,2,1,1)),
                                   (2,1,(4,2,1)),(3,1,(3,2,1,1,1,1))])
def test_independent_skew_projector_and_jm(p,r,t):
    data = mt.model(p,r,t)
    ancestors,first,last,legal = mt.dense_skew(p,r,t)
    signs = _line_signs(ancestors,first)
    gauge = np.outer(signs,signs)
    np.testing.assert_allclose(data.first,gauge*first,atol=3e-13,rtol=0)
    np.testing.assert_allclose(data.last,gauge*last,atol=3e-13,rtol=0)
    np.testing.assert_allclose(data.frame @ data.frame.T,gauge*legal,atol=3e-13,rtol=0)


@pytest.mark.parametrize("p,r,k",[(1,4,3),(2,2,3),(3,2,3),(3,1,4),(4,1,4)])
def test_lyapunov_gap_and_global_intertwiner(p,r,k):
    for t in sr.shapes(2*p*r+k):
        ends = mt.endpoints(p,r,t)
        if ends is None:
            continue
        d = mt.model(p,r,t)
        assert len(d.paths)<=2**k*factorial(k)
        gamma,lam = ends
        assert len(d.top)==len(sr.words(lam,gamma))
        h = d.source.T @ d.last @ d.source
        z = np.diag([w[-1]-(r-p) for w in d.top])
        identity = np.eye(len(d.top))
        ell = p+r
        remainder = (z @ h+h @ z+(k-1)*h)-(z @ z+ell*z)
        assert np.linalg.eigvalsh(remainder).min()>-1e-10
        shifts = np.diag(z)
        floor = shifts*(ell+shifts)/(2*shifts+k-1)
        assert np.linalg.eigvalsh(h-np.diag(floor)).min()>=-1e-10
        singular = np.linalg.svd(d.local,compute_uv=False)
        assert singular.min()>=(k+1)**(-.5)-1e-10
        assert singular.max()<=1+1e-10
        np.testing.assert_allclose(d.frame.T @ d.frame,identity,atol=3e-13,rtol=0)
        for i,s in enumerate(d.swaps):
            top_swap = mt._swap(d.top,i)
            np.testing.assert_allclose(s @ d.product,d.product @ top_swap,
                                       atol=2e-13,rtol=0)
            np.testing.assert_allclose(s @ d.frame,d.frame @ d.generators[i],
                                       atol=2e-13,rtol=0)


def test_local_polar_requires_gauge_correction():
    # The universal cup normalizes the first step uniformly, so use k=3.
    d = mt.model(2,2,(5,4,2))
    s = d.swaps[1]
    young = mt._swap(d.top,1)
    global_frame = mt.polar(d.product)
    np.testing.assert_allclose(s @ global_frame,global_frame @ young,atol=1e-14)
    assert np.linalg.norm(s @ d.frame-d.frame @ young,2)>1e-3
    np.testing.assert_allclose(d.frame @ d.frame.T,global_frame @ global_frame.T,
                               atol=1e-14)


def test_true_lr_multiplicity_two():
    p,r,t = 3,2,(5,4,3,2,1)
    d = mt.model(p,r,t)
    assert len(d.top)==6
    assert len(sr.subduction((4,3,2),(2,2,2),t))==2
    projectors = []
    for contents,rank in [((0,1,2),1),((0,1,-1),2),((0,-1,1),2),((0,-1,-2),1)]:
        op = d.tableau_projector(contents)
        np.testing.assert_allclose(op.T,op,atol=1e-13)
        np.testing.assert_allclose(op @ op,op,atol=1e-13)
        assert abs(np.trace(op)-rank)<1e-12
        basis = mt.copy_basis(op,rank)
        np.testing.assert_allclose(basis.T @ basis,np.eye(rank),atol=1e-13)
        np.testing.assert_allclose(basis @ basis.T,op,atol=1e-13)
        projectors.append(op)
    np.testing.assert_allclose(sum(projectors),np.eye(6),atol=1e-13)


@pytest.mark.parametrize("p,r,k",[(2,2,3),(3,2,3),(3,1,4)])
def test_symmetric_copy_recovers_strip_probabilities(p,r,k):
    """Recover the closed one-strip formula from the transported S_k action."""
    from strip_gram import branches, intervals
    for t in sr.shapes(2*p*r+k):
        if intervals(p,r,t) is None:
            continue
        d = mt.model(p,r,t)
        sym = d.tableau_projector(tuple(range(k)))
        full = d.frame @ sym @ d.frame.T
        weights = {}
        for path,prob in zip(d.paths,np.diag(full),strict=True):
            weights[path[-1]] = weights.get(path[-1],0.) + prob
        exact = {t[i]-i-1:float(q) for i,q in branches(p,r,t).items()}
        for u in weights.keys() | exact.keys():
            assert abs(weights.get(u,0.)-exact.get(u,0.)) < 2e-13
