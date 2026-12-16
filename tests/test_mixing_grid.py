"""Exact support and probability checks for the balanced signed-grid family."""

from fractions import Fraction
from itertools import accumulate, combinations
from math import prod

import pytest


def _sites(r, s):
    length = max(len(r), len(s))
    y = tuple(v-i for i, v in enumerate(r+(0,)*(length-len(r)), 1))
    x = tuple(v-i for i, v in enumerate(s+(0,)*(length+1-len(s))))
    assert all(a >= b >= c for a, b, c in zip(x, y, x[1:]))
    forced = {a for a, b in zip(x, y) if a == b}
    return tuple(sorted(set(x)-set(y))), tuple(sorted(set(y)-set(x))), forced


def _masses(x, y):
    def mass(t, same, opposite):
        return Fraction(prod(abs(t-z) for z in opposite),
                        prod(abs(t-z) for z in same if t != z))
    return {t: mass(t, x, y) for t in x}, {t: mass(t, y, x) for t in y}


def _entry(a, b, x, y):
    return a[x]*b[y]/(x-y)**2


def _vertical(base, end):
    diffs = [t-z for z, t in zip(base+(0,)*(len(end)-len(base)), end)]
    assert len(end) >= len(base) and set(diffs) <= {0, 1}
    return {t-i for i, (t, step) in enumerate(zip(end, diffs), 1) if step}


def _horizontal(base, end):
    assert len(base) <= len(end)
    assert all(v >= u >= w for v, u, w in
               zip(end, base+(0,)*(len(end)-len(base)), end[1:]+(0,)))


def _shape(gamma, m, hits):
    turns, rest = divmod(hits, 2*m)
    order = (*range(0, 2*m, 2), *range(1, 2*m, 2))
    bump = set(order[:rest])
    return gamma[:m]+tuple(z+turns+(i in bump) for i, z in enumerate(gamma[m:]))


def _gamma(m):
    return (10*m,)*m+tuple(range(5*m-2, m-1, -2))


@pytest.mark.parametrize("m", [4, 5, 8, 11])
def test_whole_grid_and_all_last_square_inputs(m):
    gamma = _gamma(m)
    width, height = gamma[0], len(gamma)
    conjugate = tuple(sum(z >= j for z in gamma) for j in range(1, width+1))
    v_runs = conjugate+(m,)*(2*m)
    h_runs = gamma+(m,)*(2*m)
    assert all(a >= b for counts in (v_runs, h_runs) for a, b in zip(counts, counts[1:]))
    assert sum(v_runs) == sum(h_runs) == 18*m*m-2*m

    def hit(i, j):
        if i < width or j < height:
            return int(j < height and i < gamma[j])
        return int((i-width)//m != (j-height)//m)

    def shape(i, j, area):
        if i <= width or j <= height:
            return tuple(min(i, z) for z in gamma[:j]) if i else ()
        return _shape(gamma, m, area-sum(gamma))

    previous = [()]*(len(h_runs)+1)
    totals = [0]*len(previous)
    tested = 0
    for i, degree in enumerate(v_runs):
        table_row = [hit(i, j) for j in range(len(h_runs))]
        assert sum(table_row) == degree
        totals = [a+b for a, b in zip(totals, accumulate(table_row, initial=0))]
        current = [shape(i+1, j, z) for j, z in enumerate(totals)]
        for j, star in enumerate(table_row):
            kappa, r, s, t = previous[j], current[j], previous[j+1], current[j+1]
            assert sum(t) == totals[j+1] and all(a >= b for a, b in zip(t, t[1:]))
            p, q = _vertical(kappa, r), _vertical(s, t)
            _horizontal(kappa, s)
            _horizontal(r, t)
            assert len(p)+star == len(q)
            x, y, forced = _sites(r, s)
            assert len(x) == len(y)+1
            assert forced <= p and forced <= q
            assert p-forced <= set(y) and q-forced <= set(x)
            if i >= width+m and j >= height+m:
                tested += 1
                count = sum(r)-sum(gamma)
                assert count % m == 0 and not star
                assert kappa == _shape(gamma, m, count-m)
                assert r == s == _shape(gamma, m, count)
                assert t == _shape(gamma, m, count+m)
                assert len(p) == m and not forced and len(x) == 2*m+2
                tail = y[:-1]
                assert p == set(tail[::2]) or p == set(tail[1::2])
                assert tuple(z+1 for z in tail) == x[1:-1]
                assert all(2 <= b-a <= 4 for a, b in zip(tail, tail[1:]))
        previous = current
    assert tuple(b-a for a, b in zip(totals, totals[1:])) == h_runs
    assert tested == m*m


@pytest.mark.parametrize("star", [False, True])
def test_adjacent_residue_bound_for_all_short_interlacings(star):
    for n in range(1, 5):
        for sites in combinations(range(10), 2*n-int(star)):
            x, y = sites[int(not star)::2], sites[int(star)::2]
            a, b = _masses(x, y)
            for t, z in zip(sites, sites[1:]):
                i, j = (t, z) if t in a else (z, t)
                assert _entry(a, b, i, j) >= Fraction(1, (1+z-t)**2)


def _minor_probability(a, b, q, p):
    def vandermonde(nodes):
        return prod(z-t for t, z in combinations(nodes, 2))
    det = Fraction(vandermonde(q)*vandermonde(p), prod(i-j for i in q for j in p))
    return det**2*prod(a[i] for i in q)*prod(b[j] for j in p)


@pytest.mark.parametrize("m", [4, 5, 6])
def test_last_square_exact_column_probabilities(m):
    # One even and one odd half-cycle. Every output subset is included,
    # including the new bottom row and the otherwise uncontrolled plateau.
    gamma = _gamma(m)
    for count in (m, 2*m):
        r = _shape(gamma, m, count)
        x, y, _ = _sites(r, r)
        a, b = _masses(x, y)
        p = sorted(_vertical(_shape(gamma, m, count-m), r))
        for z in x[1:-2]:
            mass = sum(_entry(a, b, z, u) for u in p)
            assert mass <= Fraction(15, 16)
        prob = [_minor_probability(a, b, q, p) for q in combinations(x, m)]
        assert min(prob) > 0 and sum(prob) == 1
        assert max(prob) <= Fraction(15, 16)**(m-3)
