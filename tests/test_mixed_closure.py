"""Compare the reference-based construction with independent signed grids."""

from itertools import combinations_with_replacement, product

import numpy as np
import pytest

from experiments.collective_reset import _columns, _inverse
from experiments.joint_seed import highest
from experiments.mixed_closure import lower_anchor, seed, shift
from experiments.signed_tile import _upper
from experiments.young_subgroup_extension import lr_count


def distance(a, b):
    r = max(len(a), len(b))
    return sum(abs(x-y) for x, y in zip(a+(0,)*(r-len(a)), b+(0,)*(r-len(b)), strict=True))


def test_lower_anchor():
    shapes = [tuple(i for i in reversed(parts) if i)
              for parts in combinations_with_replacement(range(7), 4)]
    for x, y in product(shapes, repeat=2):
        p = lower_anchor(x, y)
        assert all(n <= a and n <= b for n, a, b in zip(p, x, y))
        assert len(p) <= min(len(x), len(y))
        assert list(p) == sorted(p, reverse=True)
        assert len(set(p)) <= len(set(y))*4
        assert sum(x)-sum(p) <= distance(x, y)


@pytest.mark.parametrize("pattern", list(product((0, 1), repeat=3)))
def test_both_endpoint_controls(pattern):
    rank = 3
    choices = [((2, 1),)]
    for tag in pattern:
        choices = [v+(s,) for v in choices for s in _upper(v[-1], 1+tag, -1)
                   if len(s) <= rank]
    assert choices
    for v in choices:
        for endpoint in (0, 3):
            template = v[endpoint][:1]*rank
            budget = distance(template, v[endpoint])+3
            for j, x in enumerate(v):
                y = shift(template, sum(pattern[:j])-sum(pattern[:endpoint]), rank, 6)
                assert distance(x, y) <= budget


@pytest.mark.parametrize("x,y,d,degree", [
    ((1,), (2, 2), 2, 1), ((1, 1), (2,), 3, 1),
    ((2, 1), (1,), 3, 2), ((1,), (1, 1), 3, 2),
    ((2, 1), (2, 2, 2), 3, 1), ((1, 1), (), 2, 2),
])
@pytest.mark.parametrize("dense", (False, True))
def test_seed_prefix_removal(x, y, d, degree, dense):
    width = max(x+y)
    for end in _upper(x, degree, -1):
        if len(end) > d:
            continue
        got = seed((x, end), y, d, dense)
        expected = dict(_inverse(_columns(x, width)+(end,), highest(end, d)))
        keys = got.keys() | expected.keys()
        np.testing.assert_allclose([got.get(k, 0.) for k in keys],
                                   [expected.get(k, 0.) for k in keys],
                                   atol=5e-13, rtol=0)


@pytest.mark.parametrize("t,heights", [(1, (2, 2, 1, 1)), (2, (2, 2, 1, 1)),
                                        (1, (3, 3, 1, 1, 1, 1))])
def test_balanced_carrier_with_short_additional_plateaus(t, heights):
    q, k = sum(heights), len(heights)
    peak = tuple((k-i)*t for i, h in enumerate(heights) for _ in range(h))
    start = tuple(v-t for v in peak if v > t)
    assert len(set(start)) == k-1
    assert lr_count(start, (2*t,)*(q//2), peak) >= 1
    ref = peak[:sum(heights[:2])]
    assert distance(peak, ref) <= k*t*sum(heights[2:])
