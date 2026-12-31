"""Check the matched block with two genuine copies on both axes."""
import numpy as np

from experiments import merge_marked_radial as mr


def test_sparse_four_leaf_contraction():
    cross, hit, energy, copies = mr.model()
    assert cross.shape == (31, 31)
    assert len(copies) == 4
    np.testing.assert_allclose(cross.T @ cross, np.eye(31), atol=5e-13, rtol=0)
    swaps = cross.T @ np.diag(energy) @ cross
    equal_hit = hit[:, None] == hit[None, :]
    np.testing.assert_allclose(equal_hit*swaps, np.diag(np.diag(swaps)), atol=5e-12)


def test_four_copy_phases_vs_unrelated_radial_integration():
    leakage, residual, measured, expected = mr.compare(1.2)
    assert .031 < leakage < .034
    assert residual < .0012
    # A scalar times a real orthogonal copy change would give one eigenvalue.
    assert np.ptp(expected.real) > 1.9
    np.testing.assert_allclose(measured, expected, atol=.0012, rtol=0)
