"""Staircase multiplicity, adaptive segment accounting and paired paths."""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, groupby
from math import comb, log, prod

import pytest

from experiments.signed_tile import _upper
from experiments.streaming_induction import partitions
from experiments.young_subgroup_extension import lr_count


def _weyl(shape, rank):
    padded = shape+(0,)*(rank-len(shape))
    return prod(Fraction(padded[i]-padded[j]+j-i, j-i)
                for j in range(rank) for i in range(j))


def _stairs(k, t):
    return tuple(j*t for j in range(k, 0, -1) for _ in range(t))


@pytest.mark.parametrize("k,t", [(4, 1), (8, 1), (12, 1), (4, 2), (4, 3)])
def test_balanced_copy_dimension(k, t):
    q = k*t
    count = lr_count(_stairs(k-1, t), (2*t,)*(q//2), _stairs(k, t))
    possible = [tuple(shape) for shape in partitions(k*t*t//2)
                if len(shape) <= 2*t]
    copies = [lr_count(_stairs(k//2-1, t), x, _stairs(k//2, t))
              for x in possible]
    dims = [_weyl(x, 2*t) for x in possible]
    square = _weyl((t,)*t, 2*t)
    assert square >= 2**(t*t)
    assert sum(z*z for z in copies) == count
    assert sum(a*d for a, d in zip(copies, dims, strict=True)) == square**(k//2)
    denominator = comb(k*t*t//2+4*t*t-1, 4*t*t-1)
    assert sum(d*d for d in dims) == denominator
    assert count*denominator >= square**k >= count


def _paths(start, peak, steps, degree):
    if not steps:
        if start == peak:
            yield (peak,)
        return
    for shape in _upper(start, degree, -1):
        if len(shape) > len(peak) or any(x > y for x, y in zip(shape, peak)):
            continue
        for tail in _paths(shape, peak, steps-1, degree):
            yield (start,)+tail


@pytest.mark.parametrize("k,t", [(4, 1), (8, 1), (2, 2), (4, 2)])
def test_adaptive_segment_count(k, t):
    q = k*t
    counts = Counter()
    for path in _paths(_stairs(k-1, t), _stairs(k, t), 2*t, q//2):
        best = float("inf")
        for mask in range(1 << (2*t-1)):
            points = [0]+[j for j in range(1, 2*t) if mask >> (j-1) & 1]+[2*t]
            b, cost = 0, 0
            for l, h in zip(points, points[1:]):
                s = h-l
                c = 1+min(len(set(path[l])), len(set(path[h])))
                b += c*s*s
                cost += min(q**.5*c*(q*s)**1.25, (q*s*c)**1.5)
            bound = (2*t)**.75/q**1.75*cost+2*t/q*cost**(2/3)
            assert b <= bound+1e-10
            best = min(best, b)
        counts[best] += 1
    assert counts
    for cap in counts:
        total = sum(v for b, v in counts.items() if b <= cap)
        assert total <= (4*q+4)**(2*t)*comb(6*q*t+3*cap, 3*cap)


@pytest.mark.parametrize("t,r", [(2, 1), (3, 1), (4, 2)])
def test_paired_rectangle_paths(t, r):
    paths = list(_paths_varying_degree(t, r))
    assert len(paths) == _weyl((t,)*r, 2*r)
    for path in paths:
        prior = (t,)*t+(0,)*t
        for j, first in enumerate(path, 1):
            second = tuple(j-x for x in reversed(first))
            new = tuple(t+x for x in first)+second
            assert sorted(new, reverse=True) == list(new)
            assert all(x-y in (0, 1) for x, y in zip(new, prior, strict=True))
            assert sum(new)-sum(prior) == t
            prior = new
        assert prior == (t+r,)*t+(r,)*t


def _paths_varying_degree(t, r):
    paths = [((0,)*t,)]
    for _ in range(2*r):
        nxt = []
        for path in paths:
            state = tuple(x for x in path[-1] if x)
            for degree in range(t+1):
                for new in _upper(state, degree, -1):
                    if len(new) <= t and max(new, default=0) <= r:
                        nxt.append(path+(new+(0,)*(t-len(new)),))
        paths = nxt
    return (p[1:] for p in paths if p[-1] == (r,)*t)


@pytest.mark.parametrize("q", [2, 3, 4, 5])
def test_nearby_reference_encoding(q):
    shapes = [x[::-1] for x in combinations_with_replacement(range(q+1), q)]
    for reference in shapes:
        for shape in shapes:
            offset, mass, recovered = 0, 0, []
            for level, run in groupby(reference):
                width = len(tuple(run))
                delta = [v-level for v in shape[offset:offset+width]]
                positive = [x for x in delta if x > 0]
                negative = [-x for x in reversed(delta) if x < 0]
                assert positive == sorted(positive, reverse=True)
                assert negative == sorted(negative, reverse=True)
                mass += sum(positive)+sum(negative)
                recovered.extend(level+x for x in positive)
                recovered.extend([level]*(width-len(positive)-len(negative)))
                recovered.extend(level-x for x in reversed(negative))
                offset += width
            assert tuple(recovered) == shape
            assert mass == sum(abs(a-b) for a, b in zip(shape, reference, strict=True))


@pytest.mark.parametrize("k,t", [(16, 1), (32, 1), (48, 2), (64, 4)])
def test_early_descent_entropy(k, t):
    q, m = k*t, k*t*t
    fraction = 1/5
    exponent = 1.25*(-fraction*log(fraction)-(1-fraction)*log(1-fraction))
    assert exponent < .626 < log(2)
    for j in range(k//4+1):
        rank = q-j*t
        assert min(q//2-j*t, rank-q//2) >= q//4
        table_size = 2*j*t*t
        other = sum(comb(table_size, z)*comb(rank*t, m-z) for z in range(table_size+1))
        assert other == comb(m+j*t*t, m)
        assert log(other) <= exponent*m
