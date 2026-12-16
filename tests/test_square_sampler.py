"""Exact identities used in the rectangular Bell-state preparation."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import square_sampler as ss  # noqa: E402
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("size",range(1,11))
def test_full_conditional_walk_law(size):
    for shape in partitions(size):
        shape = tuple(shape)
        direct = dict(ss.walk_paths(shape))
        reverse = {}
        for i in ss.corners(shape):
            p = F(ss.dim(ss.remove(shape,i)),ss.dim(shape))
            paths = dict(ss.reverse_paths(shape,i))
            assert sum(paths.values()) == 1
            for path,v in paths.items():
                reverse[path] = p*v
        assert reverse == direct


def test_geometric_failure_tapes_and_capacity_coupling():
    for h in range(1,100):
        caps = ss.capacities(h)
        assert sum(caps.values()) == 1
        for u,p in caps.items():
            if not p:
                continue
            hit = F(h,2*u)
            assert F(1,8) <= hit <= F(1,2)
            # Conditional on any particular successful hop, each specified
            # failure sequence and capacity has the original joint weight / (1/h).
            for j in range(5):
                reverse = p*(1-hit)**j*hit*F(1,2*u-h)**j
                assert reverse == p*F(1,2*u)**(j+1)*h
        nxt = ss.capacities(h+1)
        mismatch = 1-sum(min(x,nxt.get(u,0)) for u,x in caps.items())
        assert mismatch <= F(2,h)


@pytest.mark.parametrize("p,r",[(1,6),(2,5),(3,3),(3,6),(5,4)])
@pytest.mark.parametrize("q",[F(1,11),F(1,2),F(9,10)])
def test_binomial_bridge_and_particle_hole_balance(p,r,q):
    w = dict(ss.weights(p,r,q))
    assert sum(w.values()) == 1
    z = {x:ss.dpp_weight(x,p,r,q) for x in w}
    den = sum(z.values())
    assert w == {x:y/den for x,y in z.items()}
    a,b = ss.second_moments(p,r,q)
    assert a == b


def test_down_update_and_regularized_residue():
    for n in range(1,15):
        for shape in partitions(n):
            shape = tuple(shape)
            p = len(shape)+2
            law = ss.down(shape)
            for i in ss.corners(shape):
                assert ss.add_residues(shape,i)[0] == law
            for c,rate in law.items():
                z = p+c+1j
                direct = ss.rational(z,shape,p)
                expanded = z-p-sum(n*float(w)/(z-p-x) for x,w in law.items())
                assert abs(direct-expanded) < 2e-12
                assert abs(direct) >= n*float(rate)/5


def test_clamp_and_resort_contraction_on_guessed_histories():
    for start in [(4,4,3,1),(3,2,1)]:
        trials = list(product(range(len(start)),repeat=3))
        for a,b in product(trials,repeat=2):
            x,y = ss.guess(start,a),ss.guess(start,b)
            assert all(i<=j for i,j in zip(x,start))
            assert ss.l1(x,y) <= 2*sum(i!=j for i,j in zip(a,b,strict=True))
