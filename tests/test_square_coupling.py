"""Exact small comparisons of the shared-tape paths in qft-square-sampler."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import square_sampler as ss  # noqa: E402


def diagrams(p, r):
    for coords in combinations(range(p+r), p):
        part = tuple(x-p+i+1 for i,x in enumerate(coords[::-1]))
        if sum(part):
            yield tuple(x for x in part if x)


def grow(a,b):
    a = a+(0,)*(max(len(a),len(b))-len(a))
    b = b+(0,)*(len(a)-len(b))
    return tuple(max(x,y) for x,y in zip(a,b,strict=True))


@lru_cache(maxsize=None)
def first_divergence(small,large):
    """Probability of divergence, pessimistically counting capacity changes.

    Shared start rejection on the same codebook agrees on the intersection.
    At a common cell, a uniform threshold couples the two possible capacities.
    When these agree, rejection at the shared capacity agrees precisely if the
    larger walk's first accepted choice belongs to the smaller hook.
    """
    assert grow(small,large) == large

    @lru_cache(maxsize=None)
    def agree(cell):
        left,right = ss.moves(small,cell),ss.moves(large,cell)
        if not right:
            return F(1)
        if not left:
            return F(0)
        a,b = ss.capacities(len(left)),ss.capacities(len(right))
        # The upper capacity is selected by an initial threshold interval.
        # Across a bin boundary the shared capacity occupies opposite ends.
        def interval(law,cap):
            if cap == max(law):
                return F(0),law[cap]
            return 1-law[cap],F(1)
        same = F(0)
        for cap in a.keys() & b.keys():
            x,y = interval(a,cap)
            z,w = interval(b,cap)
            same += max(0,min(y,w)-max(x,z))
        return same*sum(agree(y) for y in left)/len(right)

    return 1-sum(agree((i,j)) for i,x in enumerate(small)
                 for j in range(x))/sum(large)


@lru_cache(maxsize=None)
def exits_outside(small,large):
    law = ss.down(large)
    return sum(law[large[i]-1-i] for i in ss.corners(large)
               if i >= len(small) or large[i] > small[i])


@pytest.mark.parametrize("p,r",[(1,16),(2,7),(3,4),(4,4)])
def test_agreement_through_union_and_true_rate_only(p,r):
    shapes = list(diagrams(p,r))
    for a,b in product(shapes, repeat=2):
        u = grow(a,b)
        for small in (a,b):
            # Includes the cases where occupancy or width jumps abruptly.
            assert first_divergence(small,u) <= 5*exits_outside(small,u)
        distance = 2*sum(u)-sum(a)-sum(b)
        assert exits_outside(a,u)+exits_outside(b,u) <= 10*distance*max(ss.down(a).values())


@pytest.mark.parametrize("p,r",[(1,12),(2,6),(4,3),(3,5)])
def test_row_and_column_prefix_ratios(p,r):
    rect = (r,)*p
    n = p*r
    for down in (False,True):
        w,h = (p,r) if down else (r,p)
        fraction = F(1)
        for j in range(w):
            fraction *= F((h+j)*(w-j),(j+1)*(n-j))
            complement = (w,)*(h-1)+(w-j-1,)
            assert fraction == F(ss.dim(tuple(x for x in complement if x)),ss.dim(rect))
