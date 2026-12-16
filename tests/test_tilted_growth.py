from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from streaming_induction import partitions  # noqa: E402
from strip_lift import extensions  # noqa: E402
from tilted_growth import classify,grover,tilt  # noqa: E402


@pytest.mark.parametrize("mu",[(),(1,),(2,1),(4,2,1),(6,4,3,1)])
@pytest.mark.parametrize("r",[1,2,3,4])
def test_exact_canonical_skeleton_and_clipped_amplitudes(mu,r):
    paths = tuple(extensions(mu,r))
    counts = Counter(nu for nu,_ in paths)
    for part in partitions(r):
        for radius in [2,4,8*r*r]:
            total = F()
            for nu,word in paths:
                proposal,local,adjust,base,target,clipping = tilt(
                    mu,word,tuple(part),counts[nu],r,radius)
                assert 0<=local<=1 and 0<adjust<=1 and 0<clipping<=1
                assert F(1,4)<base<=1
                assert proposal*local*adjust==base*target*clipping
                total += target
            assert total==1


@pytest.mark.parametrize("radius",[2,3,6])
def test_follower_code_and_nonsorted_anchors(radius):
    for order in permutations((0,1,1,4,12)):
        sizes,followers = classify(order,radius)
        assert len(followers)==len(order)-len(sizes)
        for i in followers:
            assert any(j<i and j not in followers and
                       abs(order[i]-order[j])<=len(order)*radius for j in range(i))


def test_positive_filter_with_one_round_and_rare_losses():
    # Exact success amplitude 1/2 means clean deterministic output.
    assert grover(F(1,2))==1
    rng = np.random.default_rng(146)
    for _ in range(120):
        v = rng.random(10)
        v /= np.linalg.norm(v)
        clipping = rng.random(10)
        k = v*clipping/2
        out = k*(3-4*np.vdot(k,k))
        assert np.linalg.norm(out)<=1+1e-14
        # Include the entire failed vector in the clean norm.
        assert 2-2*np.vdot(v,out)<=6*np.sum(v**2*(1-clipping))+1e-14


def test_corrected_large_close_pair_without_clipping():
    # Two successive additions to a long first row. All legal orders are
    # forced to be in row order, h=2 and the symmetric label has c=d=t=1.
    b,radius,batch = 2,32,5
    theta = F(1,16*b*batch)
    code = theta/(b*(2*b*radius+1))
    q1,q2 = F(1,10**7+1),F(1,10**7+2)
    follower = b*(1-theta)*q2/code
    assert 0<follower<1
    proposal = (1-theta)*q1*code
    assert proposal*follower==2*q1*q2*(1-theta)**2


@pytest.mark.parametrize("prefix",[(),(3,),(2,1),(3,1,1)])
@pytest.mark.parametrize("types",[
    ((2,),(1,1)), ((2,1),(2,)), ((2,),(2,),(2,)), ((1,1,1),(2,1)),
])
def test_density_contraction_from_arbitrary_prefix(prefix,types):
    # Compare the actual exact endpoint density to both upper bounds,
    # without constructing matrices for large skew modules.
    from collections import Counter, defaultdict
    from itertools import product
    from math import factorial, prod
    from plancherel_path import dim, growth, addable
    from young_subgroup_extension import lr_count

    def propagate(mu,blocks):
        law = {mu:F(1)}
        for alpha in blocks:
            r = sum(alpha)
            nxt = defaultdict(F)
            for shape,p in law.items():
                endpoints = {shape}
                for _ in range(r):
                    endpoints = {child for x in endpoints for child in addable(x).values()}
                a = sum(shape)
                for nu in endpoints:
                    c = lr_count(shape,alpha,nu)
                    if c:
                        nxt[nu] += p*F(factorial(a)*factorial(r)*dim(nu)*c,
                                      factorial(a+r)*dim(shape)*dim(alpha))
            assert sum(nxt.values())==1
            law = nxt
        return law

    def moment(mu):
        ordinary = {mu:F(1)}
        for _ in range(sum(map(sum,types))):
            nxt = defaultdict(F)
            for x,p in ordinary.items():
                for y,q in growth(x).items():
                    nxt[addable(x)[y]] += p*q
            ordinary = nxt
        return sum(p*p/ordinary[x] for x,p in propagate(mu,types).items())

    def cycles(g):
        unseen = set(range(len(g)))
        lengths = []
        while unseen:
            i = min(unseen)
            k = 0
            while i in unseen:
                unseen.remove(i)
                i = g[i]
                k += 1
            lengths.append(k)
        return tuple(sorted(lengths))

    sizes = [sum(a) for a in types]
    factors = [tuple(cycles(g) for g in permutations(range(r))) for r in sizes]
    classes = Counter(tuple(sorted(sum(parts,()))) for parts in product(*factors))
    class_bound = sum(F(k*k*prod(z**v*factorial(v) for z,v in Counter(c).items()),
                        factorial(sum(sizes))) for c,k in classes.items())
    assert 1<=moment(prefix)<=moment(())<=class_bound
