"""Compare compact tight-cut cells with full open-grid matrices."""

from itertools import combinations
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fourier.amatrix import a_matrix_from_contents  # noqa: E402
from open_round import _grid  # noqa: E402


def at(shape, i):
    assert i >= 1
    return shape[i-1] if i <= len(shape) else 0


def shape(rows):
    w = tuple(rows)
    assert all(u >= v >= 0 for u, v in zip(w, w[1:]))
    return tuple(x for x in w if x)


def envelope(r, s, a, b):
    return shape(at(s, j)+a if j <= b else min(at(s, j)+a, at(r, j-b))
                 for j in range(1, b+len(r)+1))


def delta(v, h, r, s, a, b):
    assert sum(r)+sum(h) == sum(s)+sum(v)
    return sum(envelope(r, s, a, b))-sum(s)-sum(v[:a])+sum(h[b:])


def fixed(r, s, a, b):
    return set(range(1, b+1)) | {
        i+b for i in range(1, len(r)+1) if at(r, i)-a > at(s, i+b)}


def modes(r, s, before, after, j):
    a, b = before
    d = fixed(r, s, *after)
    blocked = {i+j for i in range(1, len(r)+1) if at(r, i) < a+at(s, i+b)}
    assert not blocked & d
    active = sorted(set(range(1, len(r)+j+1))-d-blocked)
    return active, d, blocked


def gauge(rows, chosen, d):
    return sum(sum(i < j for i in d) for j in rows if j in chosen)


def reduced_cell(lo, sw, ne, bit, r, s, before, after, i, j, omit_phase):
    old, d, blocked = modes(r, s, before, after, j-1)
    new, _, following = modes(r, s, before, after, j)
    assert len(new) == len(old)+1
    assert all(at(sw, k) == at(ne, k)+1 for k in d)
    assert all(at(sw, k) == at(ne, k+1) == at(r, k-j+1) for k in blocked)
    # Materialize only ordered mode lists, using absolute row names.
    y = {k: at(sw, k)-k for k in old}
    x = {k: at(ne, k)+1-k for k in new}
    f = {k for k in old if x.get(k) == y[k]}
    free_x = [k for k in new if x[k] not in y.values()]
    free_y = [k for k in old if y[k] not in x.values()]
    assert len(free_x) == len(free_y)+1
    one = a_matrix_from_contents(np.array([x[k] for k in free_x], float),
                                 np.array([y[k] for k in free_y], float))
    # a_matrix uses descending contents and star first. Reindex its
    # rows and columns by increasing physical content with star last.
    rows, cols = free_x[::-1], free_y[::-1]+[None]
    one = one[::-1, ::-1]
    matrix = {(k, l): one[a, b] for a, k in enumerate(rows)
              for b, l in enumerate(cols)}
    matrix.update({(k, k): 1. for k in f})
    selected = [k for k in old[::-1] if at(sw, k) > at(lo, k)]
    inputs = selected + ([None] if bit else [])
    assert f.issubset(selected)
    for chosen in combinations((k for k in new[::-1] if k in f or k in rows), len(inputs)):
        if not f.issubset(chosen):
            continue
        minor = np.array([[matrix.get((k, l), 0.) for l in inputs] for k in chosen])
        exp = gauge(old, selected, d)+gauge(new, chosen, d)
        sign = 1 if omit_phase else (-1)**exp
        target = shape(at(ne, k)+int(k in d or k in chosen) for k in range(1, len(r)+j+1))
        assert all(at(target, k) == at(r, k-j) for k in following)
        yield target, sign*np.linalg.det(minor.reshape((len(chosen),)*2))


def recover_boundary(cuts, path, r, s):
    p = cuts[-1][0]

    def entry(i, j, row):
        return at(path[p-i+j], row)

    def saturated(t, row):
        a, b = cuts[t]
        return at(r, row) > at(s, row+b)+a

    base = []
    for row in range(1, len(r)+1):
        t = next(t for t in range(1, len(cuts)) if not saturated(t, row))
        a, b = cuts[t-1][0], cuts[t][1]
        base.append(entry(a, b, row+b)-a)
    source = [None]*len(path)
    source[p] = shape(base)
    for t in range(1, len(cuts)):
        a0, b0 = cuts[t-1]
        a, b = cuts[t]
        for i in range(a0+1, a+1):
            source[p-i] = shape(base[row-1]+i if saturated(t, row)
                                else entry(i, b, row+b) for row in range(1, len(r)+1))
        for j in range(b+1, b0+1):
            source[p+j] = shape(entry(a0, j, row)-a0 if row <= j or saturated(t-1, row-j)
                                else at(base, row-j) for row in range(1, len(r)+j+1))
    return tuple(source)


def check(v, h, r, s, cuts, omit_phase=False):
    src, dst, expected = _grid(v, h, r, s)
    p, q = len(v), len(h)
    cuts = ((0, q),)+cuts+((p, 0),)
    assert all(delta(v, h, r, s, a, b) == 0 for a, b in cuts)
    assert sum(len(modes(r, s, x, y, x[1])[0]) for x, y in zip(cuts, cuts[1:])
               if x[0] < y[0] and x[1] > y[1]) <= q+2*len(r)
    nw, blocks, se = [], [], []
    for before, after in zip(cuts, cuts[1:]):
        a0, b0 = before
        a, b = after
        for i in range(a0+1, a+1):
            nw.extend((i, j) for j in range(1, b+1))
            blocks.extend((i, j, before, after) for j in range(b+1, b0+1))
            se.extend((i, j) for j in range(b0+1, q+1))
    assert len(nw)+len(blocks)+len(se) == p*q
    # Along NW, use the explicit boundary map directly on input
    # paths, including the phases of every forced full minor.
    states = {}
    for c, (path, mask) in enumerate(src):
        vp, hp = path[p::-1], path[p:]
        result, sign = list(path), 1
        for i, j in nw:
            assert mask & (1 << ((i-1)*q+j-1))
            mask ^= 1 << ((i-1)*q+j-1)
            result[p-i+j] = envelope(vp[i], hp[j], i, j)
            sign *= (-1)**(sum(vp[i])-sum(vp[i-1])+j-1)
        assert recover_boundary(cuts, result, r, s) == path
        assert (tuple(result), mask) not in states
        states[tuple(result), mask] = sign*np.eye(len(src))[c]
    for i, j, before, after in blocks:
        pos, bit = p-i+j, 1 << ((i-1)*q+j-1)
        nxt = {}
        for (path, mask), row in states.items():
            sw, lo, ne = path[pos-1:pos+2]
            for new, z in reduced_cell(lo, sw, ne, bool(mask & bit), r, s,
                                       before, after, i, j, omit_phase):
                label = path[:pos]+(new,)+path[pos+1:], mask & ~bit
                nxt[label] = nxt.get(label, 0.)+z*row
        states = nxt
    # SE passes row increments through with sign +1.
    final = {}
    for (path, mask), row in states.items():
        assert mask == 0
        path = list(path)
        for i, j in se:
            pos = p-i+j
            sw, lo, ne = path[pos-1:pos+2]
            assert all((at(sw,k)-at(lo,k))*(at(ne,k)-at(lo,k)) == 0
                       for k in range(1, len(r)+j+1))
            path[pos] = shape(at(sw,k)+at(ne,k)-at(lo,k) for k in range(1, len(r)+j+1))
        final[tuple(path), mask] = row
    assert set(final) == set(dst)
    actual = np.array([final[row] for row in dst])
    if not omit_phase:
        np.testing.assert_allclose(actual, expected, atol=5e-14, rtol=0)
    return len(src), np.max(np.abs(actual-expected))


CASES = [
    ((3, 3, 1, 1), (3, 3, 1, 1), (), (), ((2, 2),)),
    ((5, 6, 1), (5, 1, 2), (6, 4, 1, 1), (4, 4), ((2, 1),)),
    ((4, 4, 2), (7, 1), (3, 3, 3, 3), (5, 3, 2), ((2, 1),)),
    ((5, 5, 2), (6, 2, 2), (5, 5, 2), (4, 4, 1, 1), ((2, 1),)),
    ((5, 6, 2), (5, 6, 1), (3, 3, 3, 1, 1, 1), (3, 3, 3, 2), ((2, 2),)),
    ((4, 5, 2), (7, 7, 1), (3, 3, 1, 1), (6, 3, 3), ((2, 2),)),
    ((7, 2, 1), (6, 1), (5, 2, 2, 1, 1, 1), (4, 3, 2), ((1, 1),)),
    ((7, 1), (5, 2, 1), (5, 2, 2, 1, 1), (5, 3, 3), ((1, 1),)),
    ((5, 3, 1), (6, 3, 1), (3, 3, 3), (3, 2, 2, 1, 1, 1), ((1, 2), (2, 1))),
    ((7, 1, 1), (5, 3, 1), (2, 2, 2, 1, 1, 1, 1), (2, 2, 2, 1, 1, 1, 1), ((1, 2), (2, 1))),
]


@pytest.mark.parametrize("case", CASES)
def test_full_columns_and_ambient_rows(case):
    assert check(*case)[0] >= 2


@pytest.mark.parametrize("case", CASES)
def test_automatic_staircase(case):
    v, h, r, s, supplied = case
    cuts = tuple((a, b) for a in range(len(v)+1) for b in range(len(h), -1, -1)
                 if delta(v, h, r, s, a, b) == 0)
    assert set(supplied) <= set(cuts)
    assert all(x[1] >= y[1] for x, y in zip(cuts, cuts[1:]))
    assert check(v, h, r, s, cuts[1:-1])[0] >= 2


@pytest.mark.parametrize("case", CASES[3:8])
def test_deleting_scattered_wires_needs_phase(case):
    assert check(*case, omit_phase=True)[1] > .1


@pytest.mark.parametrize("d", [2, 4, 8, 16])
def test_open_half_filling(d):
    k = d**2
    cuts = [(i, k-i) for i in range(0, k+1, d)]
    h = tuple(2*k-(i//d+1)*d+d//2 for i in range(k))
    r = tuple(2*k-i+k*(i <= k) for i in range(1, 2*k))
    s = tuple(sum(col >= i for col in r) for i in range(1, r[0]+1))
    assert sum(h)-sum(max(0, u-v) for u, v in zip(r, s)) == k*k//2
    assert all(delta(h, h, r, s, a, b) == 0 for a, b in cuts)
    charge = 0
    for left, right in zip(cuts, cuts[1:]):
        active = [len(modes(r, s, left, right, j)[0])
                  for j in range(right[1], left[1]+1)]
        assert all(n == m+1 for m, n in zip(active, active[1:]))
        charge += d*d*max(active)
    assert charge <= d*d*(k+2*len(r))
