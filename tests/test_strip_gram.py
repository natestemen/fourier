"""Test strip transport, the symmetric path gauge and fixed-path loss."""
from fractions import Fraction
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import square_recoupling as sr  # noqa: E402
from strip_gram import (branches, fixed_gram, intervals, marked, pieri_last,  # noqa: E402
                        remove, young_branches, young_fixed)


@pytest.mark.parametrize("p,r,k",[(1,3,3),(2,1,3),(2,2,2),(3,1,3),(2,2,4)])
def test_exact_specht_weights(p,r,k):
    for t in sr.shapes(2*p*r+k):
        allowed = intervals(p,r,t) is not None
        assert int(allowed) == len(sr.subduction(marked(p,r,k),(r,)*p,t))
        if allowed:
            exact = branches(p,r,t)
            dense = young_branches(p,r,t)
            assert exact.keys() == dense.keys()
            assert sum(exact.values()) == 1
            for i,h in exact.items():
                assert abs(float(h)-dense[i]) < 3e-13


@pytest.mark.parametrize("p,r,k,l",[(1,2,3,2),(2,1,2,1),(2,1,2,2),
                                     (2,2,2,0),(2,2,1,1),(3,1,2,2)])
def test_top_gram(p,r,k,l):
    assert abs(float(fixed_gram(p,r,k,l))-young_fixed(p,r,k,l)) < 5e-13


@pytest.mark.parametrize("start,end",[((4,2),(6,4,2)), ((3,1),(5,3,1)),
                                       ((8,6,3,2),(9,7,5,3,1)), ((),(7,))])
def test_symmetric_path_law(start,end):
    def weight(path):
        h = Fraction(1)
        t = end
        for i in reversed(path):
            h *= pieri_last(start,t)[i-1]
            t = remove(t,i-1)
        return h
    weights = [weight(w) for w in sr.words(start,end)]
    assert sum(weights) == 1 and min(weights) > 0
    v = np.array([sqrt(h) for h in weights])
    for op in sr.generators(start,end):
        np.testing.assert_allclose(op @ v,v,atol=2e-15,rtol=0)


@pytest.mark.parametrize("p,r,k",[(2,6,5),(3,4,5),(4,3,4),(5,2,5),(8,1,6)])
def test_predecessor_support_and_conditioning(p,r,k):
    for t in sr.shapes(2*p*r+k):
        if intervals(p,r,t) is None:
            continue
        probs = branches(p,r,t)
        assert sum(probs.values()) == 1
        assert set(probs) == {i for i,v in enumerate(t) if
                              (i+1 == len(t) or t[i+1] < v) and
                              intervals(p,r,remove(t,i)) is not None}
        for i,h in probs.items():
            ratio = h*(p+r+k-1)/(2*p+t[i]-1-i)
            assert Fraction(1,k*(k+2)*(k+1)**2) <= ratio <= (k+1)**2


def test_exponential_fixed_path_loss():
    p = 100000
    k = 100
    assert fixed_gram(p,p,k,k) < Fraction(1,10**24)
    assert fixed_gram(p,p,k,0) < Fraction(1,10**12)


@pytest.mark.parametrize("p,r,k",[(1,4,3),(2,2,3),(3,1,3)])
def test_full_history_reconstruction(p,r,k):
    """Compare signed products to a single permutation of all k marks."""
    a = (r,)*p
    n = p*r

    def signed_history(t,j):
        if not j:
            line, = sr.subduction(a,a,t)
            return dict(zip(sr.words(a,t),line[:,0],strict=True))
        prev = marked(p,r,j-1)
        line, = sr.subduction(marked(p,r,j),a,t)
        pos = {w:i for i,w in enumerate(sr.words(prev,t))}
        v = np.zeros(len(pos))
        for w,amp in zip(sr.words(marked(p,r,j),t),line[:,0],strict=True):
            v[pos[(1,)+w]] = amp
        v = sr.action(prev,t,(n,)+tuple(range(n))) @ v
        answer = {}
        for i,h in branches(p,r,t).items():
            u = remove(t,i)
            lower, = sr.subduction(prev,a,u)
            overlap = sum(v[pos[w+(i+1,)]]*amp for w,amp in
                          zip(sr.words(prev,u),lower[:,0],strict=True))
            coeff = np.sign(overlap)*sqrt(h)
            for w,amp in signed_history(u,j-1).items():
                answer[w+(i+1,)] = coeff*amp
        return answer

    for t in sr.shapes(2*n+k):
        if intervals(p,r,t) is None:
            continue
        history = signed_history(t,k)
        perm = tuple(range(n,n+k))+tuple(range(n))
        pos = {w:i for i,w in enumerate(sr.words(a,t))}
        v = np.zeros(len(pos))
        line, = sr.subduction(marked(p,r,k),a,t)
        for w,amp in zip(sr.words(marked(p,r,k),t),line[:,0],strict=True):
            v[pos[(1,)*k+w]] = amp
        actual = sr.action(a,t,perm) @ v
        np.testing.assert_allclose([history.get(w,0.) for w in pos],actual,
                                   atol=3e-13,rtol=0)


@pytest.mark.parametrize("p,r,k",[(1,12,4),(3,3,5),(4,2,5),(5,1,7)])
def test_dimension_weighted_spectral_estimate(p,r,k):
    from crossed_rectangles import hook_density
    for u in sr.shapes(2*p*r+k-1):
        if intervals(p,r,u) is None:
            continue
        q, b = {}, {}
        for i,v in enumerate(u+(0,)):
            if i == 2*p or (i and u[i-1] == v):
                continue
            t = list(u)+( [0] if i == len(u) else [] )
            t[i] += 1
            t = tuple(t)
            c = v-i
            ratio = hook_density(t)/hook_density(u)
            q[c] = (2*p+c)*ratio
            if intervals(p,r,t) is not None:
                b[c] = ratio*branches(p,r,t)[i]*Fraction(k*(p+r+k-1),p+k-1)
        assert sum(b.values()) == 1
        for c in b:
            assert sum(x/(d-c)**2 for d,x in q.items() if d != c) <= q[c]
            assert sum(x/(d-c)**2 for d,x in b.items() if d != c) <= (
                k*(k+2)*(k+1)**4*b[c])
