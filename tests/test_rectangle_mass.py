"""Check the small-mass construction with an arbitrary rectangular start."""

from collections import defaultdict
from itertools import permutations, product
from math import comb, factorial, sqrt

import numpy as np
import pytest

from experiments.collective_reset import (
    _closed, _columns, _inverse, _inversions, _join, _lengths, _margins, _twist,
)
from experiments.fused_frontier import _initial
from experiments.open_window import evolve, in_phase, out_phase, swap_output
from experiments.pieri_stream import add_row, skew_weight, strip_paths, transpose


def _check(actual, target):
    keys = actual.keys() | target.keys()
    assert abs(sum(a*a for a in actual.values()) - 1) < 1e-12
    np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                               [target.get(k, 0) for k in keys], atol=3e-13, rtol=0)


def _left(v, h):
    """The left rectangle via the transposed rectangular residual."""
    p, q = len(v)-1, len(h)-1
    vt, ht = tuple(map(transpose, h)), tuple(map(transpose, v))
    assert vt == _columns(vt[-1], q)
    gauge = _twist(v, True) * _twist(h, False)
    for mask, x in _inverse(vt, ht):
        sites = [i*q+j for j in range(q) for i in range(p) if mask & (1 << (j*p+i))]
        yield sum(1 << t for t in sites), gauge * (-1)**_inversions(sites) * x


def _hole_grid(nw, a, r, holes):
    """Forward grid on the missing sites, with both complement phases."""
    v, h = _margins(nw, a, r)
    other = nw ^ ((1 << (a*r))-1)
    assert other.bit_count() == holes
    masks, paths, grid = _closed(tuple(r-i for i in v), tuple(a-j for j in h))
    phase = in_phase((((),)*(a+r+1), nw), v, r, 0)
    for cut, value in zip(paths, grid[:, masks.index(other)], strict=True):
        original = swap_output((cut, 0), a, r, 0, 0)
        yield original[0], phase * out_phase(original, r) * value


def _both_tails(u, w):
    """Use the residual identity's LHS for each of the two Bell states.

    test_rectangle_residual checks their explicit RHS independently.
    """
    mu = u[0]
    assert mu == w[0] == (mu[0],)*len(mu) and u[-1] == w[-1]
    a, r, s, t = mu[0], len(mu), len(u)-1, len(w)-1
    mass = sum(u[-1])-a*r
    top, left = _columns(mu, a), tuple(mu[:i] for i in range(r+1))
    start = sorted(_initial(_lengths(u), _lengths(w), mu, mu, True))
    end, grid = evolve(start, _lengths(u), t, 1)
    row = end.index((w+u[-2::-1], 0))
    result = defaultdict(float)
    for (path, se), scale in zip(start, grid[row], strict=True):
        kappa = path[s]
        holes = a*r-sum(kappa)
        assert holes == mass-se.bit_count() >= 0
        prefix = _columns(kappa, a)
        middle = defaultdict(float)
        for mask, x in _left(prefix+path[s-1::-1], left):
            nw, sw = mask & ((1 << (a*r))-1), mask >> (a*r)
            assert sw.bit_count() == holes
            for cut, y in _hole_grid(nw, a, r, holes):
                middle[sw, cut] += x*y
        for (sw, cut), amplitude in middle.items():
            if cut[r:][::-1] != prefix:
                assert abs(amplitude) < 1e-13
                continue
            for upper, z in _inverse(top, cut[:r+1]+path[s+1:]):
                mask = upper | (_join(sw, se, s, r, t) << (a*(r+t)))
                result[mask] += scale*amplitude*z
    _check(result, dict(_inverse(top+u[1:], left+w[1:])))
    return result


def _extensions(mu, lam):
    rows = list(mu) + [0]*(len(lam)-len(mu))
    path = [mu]
    for j, size in enumerate(lam):
        rows[j] = size
        path.append(tuple(x for x in rows if x))
    return tuple(path)


@pytest.mark.parametrize("u", [
    ((1,), (2,), (2, 1)),
    ((1,), (1, 1), (2, 1)),
    ((1, 1), (2, 1), (2, 1), (2, 2)),
    ((2, 2), (3, 2, 1)),
    ((2, 2), (2, 2, 1), (3, 2, 1)),
    ((2, 2), (3, 2), (3, 3)),
    ((2, 2), (3, 3)),
    ((1,), (2, 1), (2, 2)),
    ((2,), (2,), (2,)),
])
def test_cross_two_tails_and_complete_three_blocks(u):
    _both_tails(u, _extensions(u[0], u[-1]))


def _ferrers(shape):
    return (-1)**sum(comb(h, 2) for h in transpose(shape))


@pytest.mark.parametrize("mu,lam", [
    ((1,), (2, 1)),
    ((1,), (2, 2)),
    ((1, 1), (2, 2, 1)),
    ((2,), (2, 2, 1)),
    ((2, 2), (3, 2, 1)),
])
def test_nonhighest_reference_by_appending_ferrers_columns(mu, lam):
    r, p = len(mu), lam[0]
    z = lam[:r]
    u = _columns(z, p)[mu[0]:]
    w = _extensions(mu, lam)
    if len(u) > 1:
        prefix = _both_tails(u, w[:r+1])
    else:
        prefix = dict(_inverse(_columns(z, p), tuple(mu[:j] for j in range(r))+w[:r+1]))
    suffix = lam[r:]
    bottom = sum(1 << (i*len(suffix)+j) for j, n in enumerate(suffix) for i in range(n))
    phase = _ferrers(lam)*_ferrers(z)
    actual = {_join(mask, bottom, p, 2*r, len(suffix)): phase*x for mask, x in prefix.items()}
    path = tuple(mu[:j] for j in range(r))+w
    _check(actual, dict(_inverse(_columns(lam, p), path)))


@pytest.mark.parametrize("mu,lam", [
    ((1,), (2, 1)), ((2, 2), (3, 3)), ((1, 1), (2, 2, 1)),
])
def test_singleton_carrier_has_the_signed_wedge_embedding(mu, lam):
    q, degree = len(lam), sum(lam)-sum(mu)
    prefix = _columns(mu, mu[0])
    h = tuple(lam[:j] for j in range(q+1))
    actual = defaultdict(float)
    expected = defaultdict(float)
    offset = mu[0]*q
    for mask, x in _inverse(prefix+(lam,), h):
        wedge, old = mask >> offset, mask & ((1 << offset)-1)
        for word in permutations(j for j in range(q) if wedge & (1 << j)):
            value = sum(1 << (i*q+j) for i, j in enumerate(word))
            actual[old | (value << offset)] += (-1)**_inversions(word) * x / sqrt(factorial(degree))
    for end, word, contents in strip_paths(mu, degree, -1):
        if end == lam:
            v = prefix
            for row in word:
                v += (add_row(v[-1], row),)
            for mask, x in _inverse(v, h):
                expected[mask] += skew_weight(contents, -1)*x
    _check(actual, expected)


def _round(x, step, offset):
    return max(0, offset+step*((x-offset)//step))


def test_rounding_preserves_total_edits_for_some_common_offset():
    rows = [v for v in product(range(6), repeat=3) if tuple(sorted(v, reverse=True)) == v]
    for a, b, step in product(rows, rows, range(1, 8)):
        edit = sum(abs(x-y) for x, y in zip(a, b))
        costs = [sum(abs(_round(x, step, c)-_round(y, step, c)) for x, y in zip(a, b))
                 for c in range(step)]
        assert sum(costs) <= step*edit
        # Between consecutive jumps the aggregate distance is affine.
        candidates = {0, step-1}
        for x in a+b:
            candidates.update((x % step, (x+1) % step))
        assert min(costs[c] for c in candidates) == min(costs) <= edit
