"""Whole open-boundary schedule including both moving carrier changes."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from band_grid import band_transform  # noqa: E402
from seed_both import reference  # noqa: E402


@pytest.mark.parametrize("left,right", [
    ((1, 3), (3, 1)), ((3, 1), (1, 3)), ((2, 3), (3, 2)), ((1, 3, 1), (3, 1, 1)),
])
def test_moving_band_transform(left, right):
    actual, leak = band_transform(left, right)
    assert leak < 2e-14
    np.testing.assert_allclose(actual, reference(sum(left)), atol=2e-14, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(actual)), atol=2e-14, rtol=0)


def test_frozen_carriers_do_not_compute_the_transform():
    wrong, leak = band_transform((1, 3), (3, 1), omit_switch=True)
    assert leak > 0.1
    assert np.linalg.norm(wrong-reference(4)) > 1
