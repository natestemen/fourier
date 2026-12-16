from itertools import permutations
from math import prod
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from strip_window import actual, factors, mixed_kernel, separated_shapes  # noqa: E402


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_separated_windows_and_missing_mixed_factor(length):
    end, start = separated_shapes(4)
    error = 0.
    for old in permutations(range(1, 5), length):
        for out in permutations(range(1, 6), length):
            a = actual(end, start, old, out)
            parts = factors(end, start, old, out)
            assert abs(a-prod(parts)) < 1e-13
            error = max(error, abs(a-prod(parts[:2])))
    if length > 1:
        assert error > 1e-3


@pytest.mark.parametrize("k", [2, 8, 32, 128])
def test_mixed_kernel_is_well_separated_from_singular(k):
    h = mixed_kernel(k)
    assert np.linalg.svd(h, compute_uv=False)[-1] > 1/4 - 8*np.pi**2/(65*6)
    assert np.linalg.eigvalsh((h+h.T)/2)[0] > 0.047


def test_conjugated_cauchy_kernel_couples_only_through_marked_row():
    from pieri_stream import add_content, fused_block

    end, start = separated_shapes(12)
    rows, cols, a = fused_block(end, start, 1)
    xs = np.array([add_content(start, r) for r in rows])
    ys = np.array([end[r-1]-r for r in cols[1:]])
    for i, q in enumerate(xs):
        actual = (a * np.r_[0., 1./(q-ys)]) @ a.T
        expected = np.eye(len(xs))
        expected[:, i] -= a[:, 0]/a[i, 0]
        other = xs != q
        expected[other] /= (q-xs[other])[:, None]
        np.testing.assert_allclose(actual[other], expected[other], atol=2e-14)
