"""Exact exterior fusion on the opposite old-window character."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_window import (  # noqa: E402
    discrepancy, exterior, source_vectors, stream_vector, target_vectors,
)
from fourier.diagrams import partitions  # noqa: E402


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("h,expected", [(1, 437), (2, 588), (3, 466), (4, 256), (5, 109)])
def test_all_small_frames_and_unprojected_outputs(h, expected, sign):
    shapes = [tuple(p) for n in range(7) for p in partitions(n)]
    count = 0
    for r in shapes:
        for s in shapes:
            error, size = discrepancy(r, s, h, sign)
            assert error < 2e-14, (r, s, h, sign)
            count += size
    assert count == expected


def test_forced_and_blocked_ties_star_and_zero_are_distinct():
    r, s = (2, 1, 1, 1), (2, 1, 1)
    u = exterior(r, s, 3)
    assert u.forced == (-3,) and u.blocked == (-1,)
    assert u.x == (-4, -3, 0, 2)
    assert u.y == (None, -3, -2, 1)
    assert all(-3 in v for v in u.inputs+u.outputs)
    assert all(-1 not in v for v in u.inputs+u.outputs)
    assert sum(None in v for v in u.inputs) == 2
    np.testing.assert_allclose(u.one_particle.T @ u.one_particle, np.eye(4), atol=1e-14)
    np.testing.assert_allclose(u.matrix.T @ u.matrix, np.eye(3), atol=1e-14)
    # Removing the forced row and column without cofactor signs is wrong.
    assert u.matrix[0, 2] < -0.5
    assert u.matrix[2, 0] > 0.1
    assert discrepancy(r, s, 3)[0] < 1e-14


def test_wrong_star_parity_leaks_from_the_alternating_sector():
    r, s = (1,), (1,)
    source = source_vectors(r, s, 2, 1)[None, 0]
    assert len(source) == 2
    assert abs(sum(source.values())) < 1e-14
    wrong = {k: abs(v) for k, v in source.items()}
    target = target_vectors(r, s, 2, 1)
    correct = stream_vector(r, s, source, 1)
    bad = stream_vector(r, s, wrong, 1)
    # Two different unit vectors, only one of which lies in the target sector.
    for actual, mass in [(correct, 1.), (bad, 0.)]:
        amplitudes = [sum(actual.get(word, 0.)*a for word, a in v.items())
                      for v in target.values()]
        assert abs(np.dot(amplitudes, amplitudes)-mass) < 1e-13


def test_wide_strict_window_with_no_ties():
    r = (12, 9, 6, 3)
    s = (13, 10, 7, 4)
    u = exterior(r, s, 3)
    assert not u.forced and not u.blocked
    assert len(u.inputs) == len(u.outputs) == 10
    np.testing.assert_allclose(u.matrix.T @ u.matrix, np.eye(10), atol=1e-13)
    assert discrepancy(r, s, 3)[0] < 1e-13


def test_invalid_or_empty_sectors():
    with pytest.raises(ValueError, match="interlacing"):
        exterior((3,), (), 1)
    with pytest.raises(ValueError, match="sign"):
        exterior((), (), 2, 0)
    assert exterior((), (), 2).matrix.shape == (0, 0)
    assert discrepancy((), (), 0) == (0., 1)
