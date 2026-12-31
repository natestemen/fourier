"""Full multi-row transport, including the two independently decoded LR labels."""
from bisect import bisect_right
from itertools import product

import pytest

from experiments import merge_strip as strip
from experiments.box_channels import _dual
from experiments.merge_crystal import row_reading
from experiments.merge_strip_reference import arrows
from experiments.merge_third import increments


def test_one_site_cannot_serve_two_requests():
    a,d,dp = (2,1,0),(1,1,0),(1,0,-1)
    B = ((1,3),(2,),())
    assert [increments(a,d,i,B) for i in [2,3]] == [(0,1,0)]*2
    gamma,out = strip.forward(a,d,dp,B)
    assert gamma == (3,2,0)
    assert out == ((1,1),(2,),())


def test_preloaded_slots_against_literal_insertion():
    for word in product(range(1,5),repeat=5):
        preload = [(1,2),(2,0),(3,2),(4,1),(5,len(word))]
        literal = [v for v,n in preload for _ in range(n)]
        bumps = []
        for i in word:
            slot = bisect_right(literal,i)
            bumps.append(literal[slot])
            literal[slot] = i
        assert strip.insert_row(preload,word) == tuple(bumps)


def test_huge_multiplicity_uses_only_two_preload_records():
    assert strip.insert_row([(2,10**15),(4,10**15)], [2,1,3,2]) == (4,2,4,3)


@pytest.mark.parametrize("size,count,multi", [
    ((2,1,2,2),5,2), ((3,2,5,2),504,255), ((4,2,5,2),1565,933),
    ((3,3,6,3),2346,1698), ((3,2,7,4),745,505), ((4,2,7,3),5049,3530),
    ((3,1,0,0),4,0), ((1,2,5,4),3,0),
])
def test_full_paired_routing(size,count,multi):
    p,r,k,f = size
    seen = set()
    several = 0
    for a,d,dp,B,L,t,Bout,Lout,receiver,deletion in arrows(*size):
        several += sum(i!=j for i,j in zip(d,dp))>1
        gamma = tuple(x-r for x in t[:p])
        delta = tuple(x-y for x,y in zip(gamma,a))
        assert sum(delta)==f and min(delta)>=0
        assert deletion==row_reading(delta)[::-1]
        assert strip.forward(a,d,dp,B)==(gamma,Bout)
        assert strip.inverse(a,d,gamma,Bout)==(dp,B)
        result,out,other,sign = strip.route(r,a,d,dp,B,L)
        assert (result,out,other)==(t,Bout,(receiver,Lout))
        states = list(strip.capacity_trace(d,dp,B))
        assert states[-1][0]==gamma
        assert tuple(row for _,row in states)==Bout
        S = tuple(r+len(row) for row in B)
        R = tuple(r+len(row) for row in L)
        labels = (a,_dual(dp,r),_dual(d,r),d,S,R,(r,)*p,(r+f,)+(r,)*(p-1),t)
        assert sign == (-1)**sum(i-1 for shape in labels for i in row_reading(shape))
        key = (S,R,t,Bout,receiver,Lout)
        assert key not in seen
        seen.add(key)
    assert (len(seen),several)==(count,multi)
