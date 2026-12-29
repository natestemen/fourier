"""Finite representation checks for the conditional scalar-score proof draft."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import factorial

import numpy as np
import pytest


def compose(a,b):
    return tuple(a[x] for x in b)


def invert(a):
    return tuple(a.index(x) for x in range(len(a)))


def mul(g,h):
    a,b,f = g
    v,w,e = h
    return compose(a,w if f else v),compose(b,v if f else w),f^e


def swap(s):
    return s,invert(s),1


def sn_chars(p):
    """All real irreducible characters for m=3,4 from permutation actions."""
    m = len(p)
    sign = (-1)**sum(p[i]>p[j] for i,j in combinations(range(m),2))
    std = sum(i==v for i,v in enumerate(p))-1
    if m == 3:
        return (1,sign,std)
    assert m == 4
    # Nontrivial summand of the action on the three partitions into pairs.
    pairs = lambda a,b: frozenset([frozenset(a),frozenset(b)])
    pairings = {pairs((0,1),(2,3)),pairs((0,2),(1,3)),pairs((0,3),(1,2))}
    fixed = sum(frozenset(frozenset(p[x] for x in pair) for pair in z)==z for z in pairings)
    return (1,sign,std,sign*std,fixed-1)


def irrep_labels(m):
    k = len(sn_chars(tuple(range(m))))
    return list((a,b,0) for a,b in combinations(range(k),2)) + [
        (a,a,s) for a in range(k) for s in (1,-1)]


def char(pi,g):
    x,y,sign = pi
    a,b,f = g
    if f:
        return sign*sn_chars(compose(a,b))[x] if x==y else 0
    ca, cb = sn_chars(a),sn_chars(b)
    if x==y:
        return ca[x]*cb[y]
    return ca[x]*cb[y]+ca[y]*cb[x]


@pytest.mark.parametrize('m', (3,4))
def test_all_local_plancherel_labels_hidden_law_and_zero_score_trace(m):
    ps = list(permutations(range(m)))
    e = (ps[0],ps[0],0)
    d = 2*factorial(m)**2
    pis = irrep_labels(m)
    tables = [[char(pi,g) for g in product(ps,ps,(0,1))] for pi in pis]
    chis = np.array(tables)
    assert np.array_equal(chis@chis.T,d*np.eye(len(pis), dtype=int))
    hidden = []
    for pi in pis:
        dim = char(pi,e)
        q = Fraction(dim*dim,d)
        probabilities = {q*(1+Fraction(char(pi,swap(s)),dim)) for s in ps}
        assert len(probabilities)==1
        pr = probabilities.pop()
        assert 0 <= pr <= 2*q
        x,y,_ = pi
        assert q==Fraction(sn_chars(ps[0])[x]**2*sn_chars(ps[0])[y]**2, len(ps)**2)*(2 if x!=y else Fraction(1,2))
        hidden.append(pr)
    assert sum(hidden)==1 and 0 in hidden
    # Thus every tuple, including impossible minus-sign transcripts, has a
    # conditional trace independent of s, so centered edge weights cancel.
    for a,b in product(range(len(pis)),repeat=2):
        w = hidden[a]*hidden[b]
        assert sum((int(s[0]==0)-Fraction(1,m))*w for s in ps)==0


def test_literal_regular_projection_and_cluster_in_each_small_irrep():
    m = 3
    ps = list(permutations(range(m)))
    gs = list(product(ps,ps,(0,1)))
    where = {g:i for i,g in enumerate(gs)}
    d = len(gs)
    A = (ps[0],(1,0,2))
    J = [(u,u,f) for u,f in product(A,(0,1))]
    # Columns are images under |x> -> |x g>; g in J or h_s is inverted
    # by the set sum or is self-inverse. All characters here are real.
    reg = {g:np.eye(d)[:,[where[mul(x,g)] for x in gs]] for g in gs}
    P = sum(reg[g] for g in J)/len(J)
    for pi in irrep_labels(m):
        dim = char(pi,gs[0])
        Q = sum(char(pi,g)*reg[g] for g in gs)*(dim/d)
        assert np.allclose(Q@Q,Q)
        QP = Q@P
        assert np.allclose(QP@QP,QP) and np.allclose(QP.T,QP)
        den = sum(Fraction(char(pi,g),dim) for g in J)
        assert np.trace(QP)==pytest.approx(float(den)*dim**2/len(J))
        if den==0:
            continue
        for s in ps:
            val = sum(Fraction(char(pi,mul(swap(s),g)),dim) for g in J)/den
            assert np.trace(QP@reg[swap(s)])/np.trace(QP)==pytest.approx(float(val))
            assert s not in A or val==1


def test_sum_of_gram_masses_after_conditioning_on_two_distinct_labels():
    m=3
    ps = list(permutations(range(m)))
    e=(ps[0],ps[0],0)
    d=2*len(ps)**2
    pis=irrep_labels(m)
    weights={s:(int(s[0]==1)-Fraction(1,m))/len(ps) for s in ps}
    # T_pi(s,r) = Tr Q_pi(I+H_s)(I+H_r)/d is a single-copy trace.
    T={pi:{(s,r):Fraction(char(pi,e),d)*(char(pi,e)+char(pi,swap(s))+
                char(pi,swap(r))+char(pi,mul(swap(s),swap(r))))
            for s,r in product(ps,repeat=2)} for pi in pis}
    masses={(pi,pj):sum(weights[s]*weights[r]*T[pi][s,r]*T[pj][s,r]
                    for s,r in product(ps,repeat=2)) for pi,pj in product(pis,repeat=2)}
    assert all(w>=0 for w in masses.values())
    assert any(i!=j and w>0 for (i,j),w in masses.items())
    assert sum(masses.values())==Fraction((2**2-1)*(m-1),len(ps)*m*m)
