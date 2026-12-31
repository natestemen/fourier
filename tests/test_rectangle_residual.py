"""Full phase and support checks for the rectangular residual Bell identity."""

from collections import defaultdict
from itertools import product
from math import comb, sqrt

import numpy as np
import pytest

from experiments.collective_reset import _columns, _inverse, _join
from experiments.pieri_stream import transpose


def _paths(shape, rank):
    """All horizontal chains via interlacing, including empty final steps."""
    if not rank:
        if not shape:
            yield ((),)
        return
    if len(shape) > rank:
        return
    ranges = (range(y, x + 1) for x, y in zip(shape, shape[1:] + (0,)))
    for row in product(*ranges):
        for chain in _paths(tuple(x for x in row if x), rank - 1):
            yield chain + (shape,)


def _complement(shape, a, r):
    return tuple(a - x for x in reversed(shape + (0,) * (r - len(shape))) if x < a)


def _bell_sum(a, r, t, path):
    left = tuple(_complement(x, a, i) for i, x in enumerate(path[:r + 1]))
    right = tuple(_complement(x, a, r) for x in path[:r - 1:-1])
    assert left[-1] == right[-1]
    alpha = left[-1]
    assert sum(alpha) == sum(path[-1]) - sum(path[r])
    assert tuple(_complement(x, a, i) for i, x in enumerate(left)) + tuple(
        _complement(x, a, r) for x in right[-2::-1]
    ) == path

    amplitudes = defaultdict(float)
    count = 0
    for dual in _paths(transpose(alpha), a):
        count += 1
        v = tuple(transpose(shape) for shape in dual)
        for holes, x in _inverse(v, left):
            occupied = holes ^ ((1 << (a * r)) - 1)
            for hits, y in _inverse(v, right):
                backward = sum(((hits >> (i*t + j)) & 1) << (i*t + t - 1 - j)
                               for i in range(a) for j in range(t))
                amplitudes[_join(occupied, backward, a, r, t)] += x * y
    phase = (-1)**(a * comb(r, 2))
    return {mask: phase * amp / sqrt(count) for mask, amp in amplitudes.items()}


@pytest.mark.parametrize("a,r,t", [
    (1, 3, 1), (2, 1, 3), (2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 3, 3),
])
def test_all_rectangular_residual_amplitudes(a, r, t):
    shape = (a,) * r
    v = _columns(shape, a)
    for path in _paths(shape, r + t):
        expected = dict(_inverse(v, path))
        actual = _bell_sum(a, r, t, path)
        keys = expected.keys() | actual.keys()
        np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                                   [expected.get(k, 0) for k in keys],
                                   atol=3e-13, rtol=0)


def test_nontrivial_row_weight_multiplicity():
    # At alpha=(2,1) the common row type has two chains of weight (1,1,1).
    # This checks coherent addition on coincident table masks, including sign.
    alpha = (2, 1)
    assert sum(all(sum(x) == j for j, x in enumerate(v))
               for v in _paths(transpose(alpha), 3)) == 2
    path = ((), (2,), (2, 1), (3, 2, 1), (3, 3, 1), (3, 3, 2), (3, 3, 3))
    expected = dict(_inverse(_columns(path[-1], 3), path))
    actual = _bell_sum(3, 3, 3, path)
    keys = expected.keys() | actual.keys()
    assert max(abs(actual.get(k, 0) - expected.get(k, 0)) for k in keys) < 3e-13
