"""Verify normalized coupling tensors after reversing a restricted seed."""

from collections import defaultdict
from itertools import combinations
from math import comb, sqrt

import numpy as np
import pytest

from experiments.collective_reset import _closed, _columns, _inverse, _lengths


def _complement(shape, width, rank):
    return tuple(width-x for x in reversed(shape + (0,)*(rank-len(shape))) if x < width)


def _row_reverse(mask, width, rank):
    return sum((mask >> (rank*i) & ((1 << rank)-1)) << (rank*(width-1-i))
               for i in range(width))


def _highest(shape, width, rank):
    phase = (-1)**sum(comb(x, 2) for x in _lengths(_columns(shape, width)))
    mask = sum(1 << (i*rank+j) for j, n in enumerate(shape) for i in range(n))
    return mask, phase


def _hodge(mask, shape, width, rank):
    # Complement each exterior factor, then reverse their tensor order.
    def parity(bits):
        return (-1)**sum(j-k for i in range(width)
                         for k, j in enumerate(j for j in range(rank)
                                               if bits & (1 << (rank*i+j))))

    highest, sign = _highest(shape, width, rank)
    other = _complement(shape, width, rank)
    _, other_sign = _highest(other, width, rank)
    longest = (-1)**sum(comb(x, 2) for x in _lengths(_columns(other, width)))
    scale = sign * other_sign * longest * parity(highest)
    return _row_reverse(mask, width, rank) ^ ((1 << (width*rank))-1), scale * parity(mask)


def _bent_tensor(path, width, rank, reverse):
    """Contract the two copies over every H path in the common real basis."""
    first, final = path[0], path[-1]
    prefix = _columns(first, width)
    full = _columns(final, width)
    heights = _lengths(full)
    tensor = defaultdict(float)
    dimension = 0
    # Enumerate column weights by possible occupations, then get the paths.
    rows = [list(combinations(range(rank), x)) for x in heights]
    weights = {(0,)*rank}
    for choices in rows:
        weights = {tuple(n + (j in choice) for j, n in enumerate(w))
                   for w in weights for choice in choices}
    for weight in weights:
        _, cuts, _ = _closed(heights, weight)
        for cut in cuts:
            if cut[rank:][::-1] != full:
                continue
            h = cut[:rank+1]
            dimension += 1
            for mask, left in _inverse(prefix+path[1:], h):
                old = mask & ((1 << (width*rank))-1)
                tail = mask >> (width*rank)
                for ref, right in _inverse(full, h):
                    if reverse:
                        new, p = _hodge(ref, final, width, rank)
                        finish, z = _hodge(old, first, width, rank)
                        key = new, _row_reverse(tail, len(path)-1, rank), finish
                        tensor[key] += p * z * left * right
                    else:
                        tensor[old, tail, ref] += left * right
    return {label: value/sqrt(dimension) for label, value in tensor.items()}


@pytest.mark.parametrize("rank,width,path", [
    (2, 2, ((1,), (2,), (2, 1))),
    (2, 2, ((1,), (1, 1), (2, 1))),
    (3, 2, ((1,), (2, 1))),
    (3, 2, ((1,), (1, 1), (2, 1, 1))),
    (3, 2, ((1,), (2, 1), (2, 1, 1))),
    (3, 2, ((1, 1), (2, 2, 1))),
    (3, 3, ((2, 1), (2, 1), (3, 2))),
])
def test_reverse_coupling_including_phase(rank, width, path):
    reflected = tuple(_complement(t, width, rank) for t in reversed(path))
    actual = _bent_tensor(path, width, rank, False)
    back = _bent_tensor(reflected, width, rank, True)
    sign = (-1)**sum(comb(h, 2) for h in _lengths(path))
    assert abs(sum(x*x for x in actual.values()) - 1) < 5e-14
    keys = actual.keys() | back.keys()
    np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                               [sign*back.get(k, 0) for k in keys], atol=5e-14, rtol=0)


def _seed(path, width, rank):
    v = _columns(path[0], width) + path[1:]
    h = tuple(path[-1][:j] for j in range(rank+1))
    return dict(_inverse(v, h))


@pytest.mark.parametrize("rank,width,cut,path", [
    (3, 2, 2, ((1, 1, 1), (2, 1, 1), (2, 2, 1))),
    (3, 3, 2, ((2, 1, 1), (3, 2, 1))),
    (4, 2, 2, ((1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1))),
    (4, 2, 3, ((1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1))),
])
def test_trim_unchanged_bottom_rows(rank, width, cut, path):
    assert all(nu[cut:] == path[0][cut:] for nu in path)
    clipped = tuple(nu[:cut] for nu in path)
    base, phase = _highest(path[0], width, rank)
    _, old_phase = _highest(clipped[0], width, cut)
    suffix = sum(1 << (i*rank+j) for i in range(width) for j in range(cut, rank)
                 if base & (1 << (i*rank+j)))
    actual = _seed(path, width, rank)
    expected = {}
    for m, amp in _seed(clipped, width, cut).items():
        padded = sum(((m >> (i*cut)) & ((1 << cut)-1)) << (i*rank)
                     for i in range(width+len(path)-1))
        expected[suffix | padded] = phase * old_phase * amp
    keys = actual.keys() | expected.keys()
    np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                               [expected.get(k, 0) for k in keys], atol=5e-14, rtol=0)
