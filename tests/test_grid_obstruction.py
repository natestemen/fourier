"""Exact support checks for the large-free-list signed-grid history.

No numerical amplitudes or endpoint noncancellation assumptions enter.
Positive row/column weights are dropped before rational elimination.
"""
from fractions import Fraction
from itertools import accumulate

import pytest


def _conjugate(partition):
    return tuple(sum(w >= j for w in partition) for j in range(1, partition[0]+1))


def _differences(base, end):
    """A vertical strip, returned as its set of occupied contents."""
    assert len(base) <= len(end)
    diff = [v-u for u, v in zip(base + (0,)*(len(end)-len(base)), end)]
    assert set(diff) <= {0, 1}
    return {v-i for i, (v, e) in enumerate(zip(end, diff), 1) if e}


def _nonsingular(rows, cols, star):
    a = [([Fraction(1)] if star else []) + [Fraction(1, x-y) for y in cols]
         for x in rows]
    assert len(rows) == len(cols)+star
    for i in range(len(a)):
        # Every leading minor of this ordering is Cauchy, with an
        # optional constant column, so all exact pivots should exist.
        assert a[i][i] != 0
        for j in range(i+1, len(a)):
            factor = a[j][i]/a[i][i]
            for k in range(i, len(a)):
                a[j][k] -= factor*a[i][k]


def _cell(base, old, emitted, end, star):
    p, q = _differences(base, old), _differences(emitted, end)
    _differences(_conjugate(base) if base else (), _conjugate(emitted) if emitted else ())
    _differences(_conjugate(old) if old else (), _conjugate(end) if end else ())
    assert len(p)+star == len(q)
    size = max(len(old), len(emitted))
    x = [v-i for i, v in enumerate(emitted + (0,)*(size+1-len(emitted)))]
    y = [v-i for i, v in enumerate(old + (0,)*(size-len(old)), 1)]
    assert all(a >= b >= c for a, b, c in zip(x, y, x[1:]))
    forced = {a for a, b in zip(x, y) if a == b}
    assert forced <= p and forced <= q
    assert p-forced <= set(y)-set(x)
    assert q-forced <= set(x)-set(y)
    _nonsingular(sorted(q-forced), sorted(p-forced), star)
    return len(set(x)-set(y)), len(q-forced), len(forced)


@pytest.mark.parametrize(("d", "r", "m"), [(3, 1, 3), (5, 2, 4), (8, 3, 5), (16, 4, 8)])
def test_large_free_grid_history(d, r, m):
    gamma = (3*m+d+r,)*r + tuple(range(d+r-1, r-1, -1))
    u, v = gamma[0], len(gamma)
    left = _conjugate(gamma) + (r,)*(2*m)
    right = gamma + (r,)*(2*m)
    assert sum(left) == sum(right) == sum(gamma)+2*m*r
    assert all(a >= b for sizes in (left, right) for a, b in zip(sizes, sizes[1:]))

    def entry(i, j):
        if i < u or j < v:
            return int(j < v and i < gamma[j])
        i, j = i-u, j-v
        return int(i//m != j//m and (j-i) % m < r)

    def shape(i, j, count):
        if i <= u or j <= v:
            return tuple(min(i, z) for z in gamma[:j]) if i else ()
        turns, rest = divmod(count-sum(gamma), r)
        moving = tuple(gamma[r+a]+turns+(a < rest) for a in range(r))
        return gamma[:r] + moving + gamma[2*r:]

    previous, counts = [()]*(len(right)+1), [0]*(len(right)+1)
    total = 0
    for i, h in enumerate(left):
        row = [entry(i, j) for j in range(len(right))]
        assert sum(row) == h
        counts = [a+b for a, b in zip(counts, accumulate(row, initial=0))]
        current = [shape(i+1, j, s) for j, s in enumerate(counts)]
        for j, star in enumerate(row):
            a, b, c, z = previous[j], current[j], previous[j+1], current[j+1]
            assert sum(z) == counts[j+1] and all(x >= y for x, y in zip(z, z[1:]))
            result = _cell(a, b, c, z, star)
            if i >= u+m and j >= v+m:
                assert b == c and not star and result == (d+2, r, 0)
                total += result[0]
        previous = current
    assert tuple(b-a for a, b in zip(counts, counts[1:])) == right
    assert total == m*m*(d+2)
