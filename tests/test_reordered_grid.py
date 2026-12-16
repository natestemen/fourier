"""The reordering must restore both the saved seed indices and the run basis."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from double_pieri import orbit_basis, path_basis  # noqa: E402
from reordered_grid import permutation_rows, reordered_transform, stable_schedule  # noqa: E402
from seed_both import both_sides, reference  # noqa: E402


@pytest.mark.parametrize("left,right,cutoff", [
    ((2, 2), (2, 2), 1),
    ((3, 1), (1, 3), 1),
    ((4, 1), (1, 4), 1),
    ((3, 2), (2, 3), 2),
    ((2, 3), (3, 2), 1),
    ((5,), (5,), 2),
])
def test_all_columns_with_regrouping_and_label_restoration(left, right, cutoff):
    n = sum(left)
    actual, leak = both_sides(n, left, right, cutoff, transform=reordered_transform)
    assert leak < 2e-14
    np.testing.assert_allclose(actual, reference(n), atol=2e-14, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=2e-14, rtol=0)


def test_interleaved_runs_require_actual_exchanges_on_both_sides():
    left = ((2, -1), (1, 1), (1, -1), (1, 1))
    right = ((1, 1), (2, -1), (1, 1), (1, -1))
    l, gl, sl = stable_schedule(left, 1)
    r, gr, sr = stable_schedule(right, -1)
    assert len(sl) == len(sr) == 3
    assert gl == (2, 3, 0, 4, 1)
    assert gr == (3, 0, 1, 4, 2)
    assert l == ((1, 1), (1, 1), (2, -1), (1, -1))
    assert r == ((2, -1), (1, -1), (1, 1), (1, 1))
    rows = permutation_rows(gl, gr)
    assert sorted(rows) == list(range(120))
    p, q, u = reordered_transform(left, right)
    f = reference(5)
    np.testing.assert_allclose(f @ p, q @ u, atol=2e-14, rtol=0)
    # Using the grouped output basis without undoing the exchanges is wrong.
    _, grouped = path_basis(l, r)
    assert np.linalg.norm(f @ p - grouped @ u) > 0.5
    # Pullback must preserve signs of orbit vectors, not only cell counts.
    _, original = orbit_basis(left, right)
    np.testing.assert_allclose(original @ original.T, p @ p.T, atol=1e-14)
    np.testing.assert_allclose(q.T @ q, np.eye(u.shape[0]), atol=1e-14)


def test_invalid_schedules():
    with pytest.raises(ValueError, match="positive"):
        stable_schedule(((0, 1),), -1)
    with pytest.raises(ValueError, match="sign"):
        stable_schedule(((1, 1),), 0)
    with pytest.raises(ValueError, match="group sizes"):
        permutation_rows((0, 1), (0,))
