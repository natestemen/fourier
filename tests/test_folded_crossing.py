"""Check the compressed cut itself, independently of the swap ordering."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from folded_crossing import crossing, fold, staircase  # noqa: E402
from prefix_amortization_probe import corner_contents  # noqa: E402
from streaming_induction import partitions, reference_a  # noqa: E402


@pytest.mark.parametrize("size", range(1, 10))
def test_all_poles_including_nearest_neighbors_and_zero(size):
    for part in partitions(size):
        shape = tuple(part)
        x, y = corner_contents(shape)
        a = reference_a(shape)[2]
        probe = crossing(x, a[:, 0], y, 10)
        np.testing.assert_allclose(probe.exact, a[:, 1:], atol=1e-13)
        assert probe.largest_mass_ratio <= 1.5 + 1e-13
        # Relative tail for every entry, signs included.
        np.testing.assert_allclose(probe.expanded(), a[:, 1:], rtol=2**-11, atol=1e-13)


def test_selected_columns_in_a_genuinely_compressed_frame():
    errors = []
    for degree in (2, 4, 8, 12):
        probe = staircase(512, degree, [255, 256])
        q = probe.frame.basis
        assert q.shape[1] < q.shape[0]
        np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-13)
        assert probe.largest_mass_ratio < 1.5
        error = np.linalg.norm(probe.expanded()-probe.exact, 2)
        assert error <= np.sqrt(2)*2**(-degree-1)
        top, garbage = probe.amplified()
        assert np.linalg.norm(top-probe.exact, 2) + garbage <= 4*error
        errors.append(error)
    assert all(a > b for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-5


def test_child_span_is_nested_and_marked_coordinates_stay_singletons():
    x = np.arange(-1024, 1025, 2)
    alpha = 1 / np.sqrt(1. + abs(x))
    alpha /= np.linalg.norm(alpha)
    full = fold(x, alpha, [-186, -64, 5, 128, 213], 3, -2048, 4096)
    child = fold(x, alpha, [-64, 5], 3, -2048, 4096)
    f, c = full.basis, child.basis
    assert c.shape[1] < f.shape[1] < len(x)
    merge = f.T @ c
    np.testing.assert_allclose(f @ merge, c, atol=1e-13)
    np.testing.assert_allclose(merge.T @ merge, np.eye(c.shape[1]), atol=1e-13)
    for mark in (-186, -64, 128):
        assert (mark, 1) in full.leaves
        assert np.max(f[x == mark]) == 1


def test_omitting_a_target_pole_from_the_marks_is_rejected():
    with pytest.raises(ValueError, match="marked poles"):
        crossing([1, -1], [1, 1], [0], 2, marks=[1])


def test_composed_approximate_swaps_include_internal_and_failure_sectors():
    from folded_crossing import folded_induction
    from streaming_induction import direct_induction_matrix

    shape = (3, 2, 1)
    target = direct_induction_matrix(shape)
    errors = []
    for degree in (0, 3, 9, 18):
        out, internal, failure = folded_induction(shape, degree)
        physical = np.vstack((out, internal, failure))
        np.testing.assert_allclose(physical.T @ physical, np.eye(len(target)), atol=2e-14)
        errors.append(np.linalg.norm(np.vstack((out-target, internal, failure))))
        if degree == 0:
            assert min(np.linalg.norm(internal), np.linalg.norm(failure)) > 0.3
    assert all(a > b for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1.3e-11


def test_full_s6_transform_against_direct_young_matrices_with_leakage():
    from folded_crossing import folded_fourier
    from streaming_induction import direct_fourier_matrix

    target = direct_fourier_matrix(6)
    errors = []
    for degree in (0, 12, 24):
        clean, lost = folded_fourier(6, degree)
        diff = clean - target
        # Include the actual residual Gram, avoiding subtraction of near-unit norms.
        np.testing.assert_allclose(clean.T @ clean + lost, np.eye(720), atol=1e-13)
        errors.append(np.sqrt(np.linalg.norm(diff.T @ diff + lost, 2)))
    assert errors[0] > 0.3
    assert 1e-6 < errors[1] < 2e-6
    assert errors[2] < 1.3e-11
