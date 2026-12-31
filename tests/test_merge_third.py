"""Compare the first saturated interval with growth diagrams and inverse RSK."""
from collections import Counter
from itertools import product

import pytest

from experiments.box_channels import _pad
from experiments.hecke_barrier import shapes
from experiments.merge_diagrams import interval
from experiments.merge_third import direct_grid, input_arrows, output_counts, strip_arrows


def test_one_more_box_splits_two_equal_corners():
    corners = ((2,1),(2,1),(1,1),(1,))
    data = {(b,t,s) for c,t,i,s,b,l in input_arrows(3,1,(2,1),(2,)) if c==corners}
    assert data == {(((1,2),(3,),()), (3,2,2,1,1), 3),
                    (((1,3),(2,),()), (3,3,1,1,1), 2)}


@pytest.mark.parametrize("p,r,k,count", [(3,1,1,6), (2,1,3,15), (3,1,3,38),
                                         (3,2,4,305), (4,2,4,850), (3,3,5,1748),
                                         (3,2,6,855)])
def test_single_box_on_third_margin(p,r,k,count):
    total = 0
    for theta,eta in product(shapes(k),shapes(k-1)):
        if max(len(theta),len(eta))>p:
            continue
        predicted = Counter()
        for corners,t,i,s,top,left in input_arrows(p,r,theta,eta):
            a,_,_,d = corners
            a = _pad(a,2*p)
            d = _pad(d,2*p)
            grid = direct_grid(p,r,a[:p],d[:p],top,left)
            assert tuple(grid[-1,-1]) == _pad(t,2*p)
            assert s == next(j for j in range(1,i+1)
                             if interval(top,j,i)[0] == a[j-1]-d[i-1]+1)
            for u,v in product(range(1,p+1),repeat=2):
                for h in range(1,2*p+1):
                    if h>u+v:
                        expected = a[h-1]
                    elif h<=min(u,v) or h>max(u,v):
                        expected = r+a[h-1]-d[u+v-h]+(h==s and v>=i)
                    elif u>v:
                        expected = r+_pad(interval(left,v+1,u),p)[h-v-1]
                    else:
                        continue
                    assert grid[u,v,h-1] == expected
            predicted[corners,t] += 1
            total += 1
        assert predicted == output_counts(p,r,theta,eta)
    assert total == count


@pytest.mark.parametrize("p,r,k,f,count,split", [(3,1,4,2,33,19), (3,2,5,2,249,131),
                                                 (4,2,5,2,632,414), (3,3,6,3,648,486),
                                                 (3,1,6,4,33,24)])
def test_strip_can_reach_multiple_rows(p,r,k,f,count,split):
    total = divided = 0
    for theta,eta in product(shapes(k),shapes(k-f)):
        if max(len(theta),len(eta))>p:
            continue
        predicted = Counter()
        for corners,t,i,delta,top,left in strip_arrows(p,r,theta,eta):
            a,b,c,d = (_pad(x,p) for x in corners)
            assert sum(delta) == f
            assert b[p-i]-c[p-i] == f
            grid = direct_grid(p,r,a,d,top,left)
            assert tuple(grid[-1,-1]) == _pad(t,2*p)
            for j in range(1,i+1):
                raw = interval(top,j,i)
                observed = tuple(grid[j-1,i,j-1:i]-r)
                assert observed == (raw[0]-sum(delta[:j-1]),)+_pad(raw[1:],i-j)
            predicted[corners,t] += 1
            total += 1
            divided += max(delta)<f
        assert predicted == output_counts(p,r,theta,eta)
    assert (total,divided) == (count,split)
