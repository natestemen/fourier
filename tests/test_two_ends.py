"""Signed residual coordinates and raw complementary minors on open frontiers."""

from functools import lru_cache

import numpy as np
import pytest

from experiments.double_pieri import cell
from experiments.exterior_window import exterior
from experiments.fused_frontier import _initial, _step, schedules
from experiments.pieri_stream import padded


def _parts(shape, length, b):
    a = padded(shape, length)
    return (tuple(max(x-b, 0) for x in a), tuple(max(b-x, 0) for x in reversed(a)))


def _recover(plus, minus, b):
    shape = tuple(b+x-y for x, y in zip(plus, reversed(minus), strict=True))
    assert all(x >= 0 for x in shape)
    return tuple(x for x in shape if x)


def _counts(label, v, q, height, b, high, path):
    shapes, mask = label
    assert len(path) == len(shapes)
    horizon = height + q
    cost_v = cost_h = 0
    balance = []
    for shape, (i, j) in zip(shapes, path, strict=True):
        b_i = b+sum(high[:i])
        plus, minus = _parts(shape, height+j, b_i)
        assert _recover(plus, minus, b_i) == shape
        balance.append(padded(plus, horizon)+padded(minus, horizon))
    for r, ((i, j), (a, c)) in enumerate(zip(path, path[1:])):
        diff = np.subtract(balance[r+1], balance[r])
        if c == j+1:
            assert i == a and min(diff) >= 0
            cost_h += sum(diff)
        else:
            assert (a, c) == (i-1, j)
            holes = high[a]
            future = sum(((mask >> (q*a+t)) & 1) != holes for t in range(j, q))
            cost_v += sum(abs(diff))
            assert sum(abs(diff)) + future == (horizon-v[a] if holes else v[a])
    budget = sum(horizon-h if hi else h for hi, h in zip(high, v, strict=True))
    assert cost_v <= budget
    assert cost_h <= budget + sum(balance[-1])-sum(balance[0])


@lru_cache(None)
def _raw(r, s, length):
    """Add all blocked -1 wires, place the star last, keep increasing content."""
    x = [u-j for j, u in enumerate(padded(s, length))][::-1]
    y = [u-j-1 for j, u in enumerate(padded(r, length-1))][::-1]+[None]
    block = exterior(r, s, 0)
    raw = -np.array([[float(a == b) for b in y] for a in x])
    rows = [x.index(c) for c in block.x]
    cols = [y.index(c) for c in block.y]
    raw[np.ix_(rows, cols)] = block.one_particle
    np.testing.assert_allclose(np.linalg.det(raw), (-1)**(length-1), atol=1e-13)
    return raw


@lru_cache(None)
def _verify_cell(r, old, s, z, length, high):
    raw = _raw(r, s, length)

    def selected(a, b, n):
        return [n-1-t for t, (x, y) in enumerate(zip(padded(a, n), padded(b, n), strict=True))
                if (x-y) != high]

    cols = selected(r, old, length-1) + ([length-1] if z != high else [])
    for new, amp in cell(old, r, s, z, -1, 1):
        rows = selected(new, s, length)
        assert len(cols) == len(rows)
        sign = (-1)**(length-1+sum(rows)+sum(cols)) if high else 1
        value = sign * np.linalg.det(raw[np.ix_(sorted(rows), sorted(cols))])
        np.testing.assert_allclose(value, amp, atol=1e-13)


@pytest.mark.parametrize("r,s,v,h,b,high", [
    ((), (), (3, 1, 3, 1), (2,)*4, 0, (1, 0, 1, 0)),
    ((), (), (4, 0, 2, 2), (2,)*4, 0, (1, 0, 0, 1)),
    ((2, 1), (2, 1), (2, 1, 1), (1, 2, 1), 1, (0, 1, 0)),
    ((2, 1), (2, 1), (2, 1), (1, 2), 0, (1, 0)),
    ((1,), (2,), (2, 1), (1, 1, 2), 2, (1, 1)),
])
def test_two_ends_all_intermediate_states(r, s, v, h, b, high):
    p, q, height = len(v), len(h), len(r)
    path = [(i, 0) for i in reversed(range(p+1))]+[(0, j) for j in range(1, q+1)]
    basis = tuple(sorted(_initial(v, h, r, s, True)))
    assert basis
    for label in basis:
        _counts(label, v, q, height, b, high, path)
    for i, j in schedules(p, q)[2]:
        index = p-i+j
        bit = 1 << (i*q+j)
        for shapes, mask in basis:
            _verify_cell(*shapes[index-1:index+2], int(bool(mask & bit)),
                         height+j+1, high[i])
        basis, _ = _step(basis, index, bit, True, v[i])
        path[index] = i+1, j+1
        for label in basis:
            _counts(label, v, q, height, b, high, path)
