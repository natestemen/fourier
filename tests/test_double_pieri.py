"""Compare full signed-grid restrictions to the independent group matrix."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from double_pieri import cell, orbit_label, signed_transform  # noqa: E402
from seed_both import reference  # noqa: E402


@pytest.mark.parametrize("rows,cols", [
    ((1, 2), (2, 1)),
    ((2, 2), (2, 2)),
    ((2, 1, 2), (1, 2, 2)),
    ((3, 2, 1), (2, 2, 2)),
])
def test_every_character_choice(rows, cols):
    f = reference(sum(rows))
    for signs in product((-1, 1), repeat=len(rows)+len(cols)):
        left = tuple(zip(rows, signs))
        right = tuple(zip(cols, signs[len(rows):]))
        p, q, grid = signed_transform(left, right)
        np.testing.assert_allclose(f @ p, q @ grid, atol=2e-14, rtol=0)
        for basis in (p, q, grid):
            np.testing.assert_allclose(basis.T @ basis, np.eye(grid.shape[1]),
                                       atol=2e-14, rtol=0)


def test_opposite_sign_stabilizer_and_empty_sector():
    left, right = ((3, 1),), ((3, -1),)
    assert orbit_label((3, 2, 1), left, right) == (None, 0)
    p, q, grid = signed_transform(left, right)
    assert p.shape == q.shape == (6, 0)
    assert grid.shape == (0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        cell((), (), (), 2, -1, 1)
