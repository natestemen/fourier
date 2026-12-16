"""Two-projector walks on actual tagged preparations, with exterior leakage."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_exterior import preparations  # noqa: E402


@pytest.mark.parametrize("x,y", [
    ((0,), ()), ((2,), (-1,)), ((0, 3), (1,)), ((-5, 0, 7), (-6, -4, 4)),
    ((-6, 0, 2, 9), (-5, 1, 6)), ((-4, 2, 8), (-11, 1, 6)),
])
def test_prepared_overlap_and_amplification(x, y):
    k = len(x)
    p = preparations(x, y, 3)
    for w in (p.left, p.right, p.target):
        np.testing.assert_allclose(w.T @ w, np.eye(k), atol=2e-14, rtol=0)
    assert p.scalar_max <= 1.5+1e-14
    np.testing.assert_allclose(p.scaled_block(), p.target, atol=2e-14, rtol=2**-4)
    delta = np.linalg.norm(p.scaled_block()-p.target, 2)
    assert delta <= np.sqrt(k)*2**-4+1e-13
    for v in range(k+1):
        error, garbage = p.errors(v)
        assert garbage <= error + 1e-11
        assert error <= 4*v*delta+1e-10


def test_full_flag_walk_and_shared_term_failure():
    p = preparations((0, 3), (1,), 1)
    # The literal iteration touches every private flag, including unmatched.
    l, state = p.amplify(reduce=False)
    assert np.linalg.norm(state-l @ p.target, 2) < 1e-12
    # Nonstar terms touch only column zero, star terms only column one.
    # Every single term has rank <=1. A common term choice annihilates wedge².
    assert np.linalg.norm(p.shared_index(2)) == 0
    assert abs(np.linalg.det(p.scaled_block())) > 0.999999


def test_precision_includes_failure_and_obeys_public_term_schedule():
    x, y = (-6, 0, 2, 9), (-5, 1, 6)
    unrounded = preparations(x, y, 5, span=12)
    errors = []
    changes = []
    for bits in (10, 18, 36):
        p = preparations(x, y, 5, bits=bits, span=12)
        errors.append(p.errors(2))
        changes.append(np.linalg.norm(p.scaled_block()-unrounded.scaled_block(), 2))
        assert p.rounds == preparations((0, 2), (-2, 1), 5, span=12).rounds
    # Rounding can partly cancel the fixed Taylor remainder. Convergence
    # is to the truncated block, not monotonic in error to the ideal QFT.
    assert changes[2] < 1e-8 < changes[1] < changes[0]
    assert errors[0][1] > 0.005
    assert errors[2][0] < 0.001
    np.testing.assert_allclose(errors[2], unrounded.errors(2), atol=1e-8, rtol=0)


def test_cancel_ties_and_preserve_small_weights():
    with pytest.raises(ValueError, match="coincident"):
        preparations((0, 3), (0,), 1)
    with pytest.raises(ValueError, match="precision"):
        preparations((0, 100), (1,), 1, bits=1)
