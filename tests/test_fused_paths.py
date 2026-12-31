"""Entire signed columns for unequal anchors and a merged second rectangle."""
import numpy as np
import pytest

from experiments.fused_paths import cut_pair


@pytest.mark.parametrize("v,h,width,rank", [
    (((1,), (2,)), ((), (2,)), 2, 1),
    (((1,), (2, 1)), ((1,), (2, 1)), 2, 2),
    (((2,), (2, 1)), ((1,), (2, 1)), 2, 2),
    (((1, 1), (2, 1)), ((1,), (2, 1)), 2, 2),
    (((1, 1), (2, 1), (2, 2)), ((2,), (2, 2)), 2, 2),
    (((1,), (2,), (2, 1)), ((1,), (2, 1)), 2, 2),
    (((1,), (1, 1), (2, 1)), ((1,), (2, 1)), 2, 2),
    (((2, 1), (2, 1), (3, 2)), ((2,), (3, 2)), 3, 2),
    (((1, 1), (2, 2, 1)), ((1,), (2, 1), (2, 2, 1)), 2, 3),
    (((2, 1), (3, 2, 1)), ((2, 1), (3, 2, 1)), 3, 3),
    (((2, 1), (3, 2)), ((2,), (3, 2)), 3, 3),
])
def test_fused_pair(v, h, width, rank):
    got, target, counts = cut_pair(v, h, width, rank)
    assert counts and min(counts) > 0
    labels = got.keys() | target.keys()
    np.testing.assert_allclose([got.get(k, 0) for k in labels],
                               [target.get(k, 0) for k in labels], atol=2e-12, rtol=0)
