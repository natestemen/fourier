"""Direct checks of the particle-hole reduction for complete open squares."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from square_duality import compare, schedules  # noqa: E402


@pytest.mark.parametrize("h,k,r,s,size", [
    ((1,), (1,), (2, 1), (2, 1), 3),
    ((1, 1), (1, 1), (), (), 2),
    ((2, 1), (2, 1), (2, 1), (2, 1), 19),
    ((1, 2), (1, 1, 1), (2,), (2,), 15),
    ((1, 0, 2), (0, 2), (2, 1), (2,), 5),
    ((1, 1), (1, 1, 1), (2,), (2, 1), 20),
    ((1, 1, 1), (1, 1, 1), (2, 1), (2, 1), 82),
])
def test_complete_signed_transform_as_one_limiting_block_exchange(h, k, r, s, size):
    for order in schedules(len(h), len(k)):
        original, candidate = compare(h, k, r, s, 32, order=order, limit=True)
        assert original.shape == (size, size)
        np.testing.assert_allclose(candidate, original, rtol=0, atol=3e-14)
        np.testing.assert_allclose(candidate.T @ candidate, np.eye(size), atol=3e-14)


def test_finite_height_is_an_approximation_and_converges():
    errors = []
    for d in (8, 32, 128):
        original, candidate = compare((2, 1), (2, 1), (2, 1), (2, 1), d)
        np.testing.assert_allclose(candidate.T @ candidate, np.eye(19), atol=2e-14)
        errors.append(np.linalg.norm(candidate-original, 2))
    assert .25 < errors[0] < .26
    assert .019 < errors[-1] < .020
    assert all(y < .31*x for x, y in zip(errors, errors[1:]))


def test_the_phases_cannot_be_dropped():
    original, wrong = compare((2, 1), (2, 1), (2, 1), (2, 1), 32, phases=False, limit=True)
    assert np.linalg.norm(original - wrong, 2) > 1
