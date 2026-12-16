"""Skew panel routing on all orders between fixed nontrivial endpoints."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from panel_swap import _chain_basis, direct_panel, panel_swap, run_exchange  # noqa: E402
from streaming_induction import partitions  # noqa: E402
from pieri_stream import contains  # noqa: E402


@pytest.mark.parametrize("base,end,a,b,cutoff", [
    ((1,), (3, 2), 2, 2, 1),
    ((2, 1), (4, 3, 1), 2, 3, 1),
    ((2, 1), (4, 3, 1), 3, 2, 2),
    ((2, 1), (4, 3, 2), 3, 3, 2),
    ((1,), (3, 2, 2), 4, 2, 2),
    ((3, 2, 1), (4, 3, 2, 1), 2, 2, 1),
])
def test_restored_skew_panel_matches_every_young_column(base, end, a, b, cutoff):
    actual, leak = panel_swap(base, end, a, b, cutoff)
    expected = direct_panel(base, end, a, b)
    assert leak < 2e-14
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=2e-14)
    inverse, inverse_leak = panel_swap(base, end, b, a, cutoff)
    assert inverse_leak < 2e-14
    np.testing.assert_allclose(inverse @ actual, np.eye(len(actual)), atol=2e-14)


def test_all_four_letter_skew_intervals_with_small_nonempty_prefixes():
    for m in range(1, 4):
        for part in partitions(m):
            base = tuple(part)
            for shape in partitions(m+4):
                end = tuple(shape)
                if not contains(end, base):
                    continue
                actual, leak = panel_swap(base, end, 2, 2)
                assert leak < 2e-14
                np.testing.assert_allclose(actual, direct_panel(base, end, 2, 2),
                                           atol=2e-14, rtol=0)


@pytest.mark.parametrize("left,right", [
    (((2, 1),), ((2, 1),)), (((2, -1),), ((2, -1),)),
    (((2, 1),), ((2, -1),)), (((2, -1),), ((2, 1),)),
])
def test_split_equal_signs_and_direct_exterior_on_same_endpoints(left, right):
    base, end = (3, 2, 1), (4, 3, 2, 1)
    _, q = _chain_basis(base, end, left+right)
    assert q.shape == (24, 6)
    actual, leak = run_exchange(base, end, left, right)
    assert leak < 2e-14
    np.testing.assert_allclose(actual @ q, direct_panel(base, end, 2, 2) @ q,
                               atol=2e-14, rtol=0)


def test_dropping_vertical_split_phases_breaks_the_swap():
    base, end = (2, 1), (4, 3, 2)
    wrong, leak = panel_swap(base, end, 3, 3, cutoff=2, omit_phase=True)
    assert leak > 1
    assert np.linalg.norm(wrong-direct_panel(base, end, 3, 3)) > 3


def test_reject_wrong_lengths():
    with pytest.raises(ValueError, match="incompatible"):
        panel_swap((1,), (3, 2), 3, 3)
