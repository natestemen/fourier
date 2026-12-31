"""Check signed padding and erasure of a rounded restricted seed."""

from collections import defaultdict
from itertools import product

import numpy as np
import pytest

from experiments.collective_reset import _columns, _inverse


def _paths(shape, rank):
    """All H chains in an irrep, including empty steps."""
    if not rank:
        if not shape:
            yield ((),)
        return
    if len(shape) > rank:
        return
    below = shape[1:] + (0,)
    for row in product(*(range(x, y+1) for x, y in zip(below, shape))):
        for chain in _paths(tuple(x for x in row if x), rank-1):
            yield chain + (shape,)


def _padding(start, end, rank, size):
    rows = list(start) + [0] * (rank-len(start))
    targets = end + (0,) * (rank-len(end))
    path = [start]
    for first in range(0, rank, size):
        indices = range(first, min(rank, first+size))
        for _ in range(max(targets[i]-rows[i] for i in indices)):
            for i in indices:
                rows[i] += rows[i] < targets[i]
            assert rows == sorted(rows, reverse=True)
            path.append(tuple(x for x in rows if x))
    assert path[-1] == end
    return tuple(path)


def _column(path, h):
    """B_path e_h, omitting the vacuum padding rows."""
    width = path[0][0] if path[0] else 0
    v = _columns(path[0], width) + path[1:]
    return dict(_inverse(v, h))


def _highest(shape, rank):
    return tuple(shape[:j] for j in range(rank+1))


def _contract(state, width, vectors):
    """Apply the adjoint of a stack of real isometries to the low bits."""
    result = defaultdict(float)
    for mask, value in state.items():
        low = mask & ((1 << width)-1)
        for label, column in vectors.items():
            result[label, mask >> width] += value * column.get(low, 0)
    return result


@pytest.mark.parametrize("first,second", [
    (((1,), (2,), (2, 1)), ((2, 1), (2, 1, 1), (2, 2, 1))),
    (((1,), (1, 1), (1, 1, 1)), ((1, 1, 1), (2, 2, 1))),
])
def test_composition_of_local_intervals(first, second):
    rank = 3
    assert first[-1] == second[0]
    middle = first[-1]
    highest = _highest(second[-1], rank)
    initial = _column(second, highest)
    basis = {h: _column((middle,), h) for h in _paths(middle, rank)}
    assembled = defaultdict(float)
    bits = rank*(first[0][0] + len(first)-1)
    for (h, rest), coeff in _contract(initial, rank*middle[0], basis).items():
        for mask, amp in _column(first, h).items():
            assembled[mask | (rest << bits)] += coeff*amp
    direct = _column(first+second[1:], highest)
    keys = assembled.keys() | direct.keys()
    np.testing.assert_allclose([assembled.get(k, 0) for k in keys],
                               [direct.get(k, 0) for k in keys], atol=2e-13, rtol=0)


@pytest.mark.parametrize("rank,size,unit,paths", [
    (2, 1, 2, [((1,), (2,), (2, 1)), ((1,), (1, 1), (2, 1))]),
    (3, 2, 2, [((1, 1), (2, 1), (2, 2, 1)),
               ((1, 1), (1, 1, 1), (2, 2, 1))]),
    (3, 1, 2, [((2, 1), (3, 1), (3, 2)), ((2, 1), (2, 2), (3, 2))]),
    (3, 2, 2, [((2, 2), (2, 2), (2, 2, 1), (2, 2, 2))]),
    (3, 1, 2, [((1, 1), (2, 1, 1))]),
])
def test_rounded_seed_history(rank, size, unit, paths):
    mu, lam = paths[0][0], paths[0][-1]
    theta = tuple(x//unit*unit for x in mu if x >= unit)
    upper = tuple((x+unit-1)//unit*unit for x in lam)
    left = _padding(theta, mu, rank, size)
    right = _padding(lam, upper, rank, size)
    left_bits = rank*((theta[0] if theta else 0) + len(left)-1)
    copy_bits = rank*(mu[0] + len(paths[0])-1)

    # Ordinary history from an independently prepared suffix.
    labels = list(_paths(lam, rank))
    ordinary = {h: _column((lam,), h) for h in labels}
    suffix = _column(right, _highest(upper, rank))
    history = _contract(suffix, rank*lam[0], ordinary)
    assert abs(sum(x*x for x in history.values())-1) < 2e-13
    if lam == (2, 1):
        # Simply erasing a known highest vector here would lose norm.
        assert any(abs(x) > 1e-6 and h != _highest(lam, rank)
                   for (h, _), x in history.items())

    # Model the reset with a common history basis on all copies.
    left_columns = {h: _column(left, h) for h in _paths(mu, rank)}
    source = {h: _column((mu,), h) for h in left_columns}
    copies = {(i, h): _column(path, h) for i, path in enumerate(paths) for h in labels}
    for i, path in enumerate(paths):
        enlarged = left + path[1:] + right[1:]
        state = _column(enlarged, _highest(upper, rank))
        restored = defaultdict(float)
        for (h, rest), amp in _contract(state, left_bits, left_columns).items():
            for mask, value in source[h].items():
                restored[mask | (rest << (rank*mu[0]))] += amp*value

        actual = _contract(restored, copy_bits, copies)
        target = {((i, h), rest): value for (h, rest), value in history.items()}
        keys = actual.keys() | target.keys()
        np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                                   [target.get(k, 0) for k in keys], atol=2e-13, rtol=0)
