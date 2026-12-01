"""Independent conventions and finite-size checks for the GI PGM probe."""

from itertools import product
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_pgm_probe import (  # noqa: E402
    analyze, dense_reference, group_elements, group_inverse, hidden_involutions,
    identification_dimension_bound, multiply, raw_acceptance, regular_matrix,
    subset_class_average, tensor_product, wreath_irreps,
)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_irrep_degrees_and_hidden_involutions(m):
    n = factorial(m)
    identity = (tuple(range(1, m + 1)),) * 2 + (0,)
    hidden = hidden_involutions(m)
    assert len(set(hidden)) == n
    assert all(multiply(h, h) == identity for h in hidden)
    assert all(group_inverse(h) == h for h in hidden)
    irreps = wreath_irreps(m)
    assert sum(irrep.degree ** 2 for irrep in irreps) == 2 * n * n
    for irrep in irreps:
        for h in hidden:
            matrix = irrep.matrix(h)
            np.testing.assert_allclose(matrix, matrix.T, atol=2e-14)
            np.testing.assert_allclose(matrix @ matrix, np.eye(irrep.degree), atol=2e-14)
            p = (np.eye(irrep.degree) + matrix) / 2
            np.testing.assert_allclose(p @ p, p, atol=2e-14)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_wreath_representation_homomorphism(m):
    elements = group_elements(m)
    pairs = list(product(elements, repeat=2))
    if len(pairs) > 200:
        rng = np.random.default_rng(20261201)
        pairs = [pairs[i] for i in rng.choice(len(pairs), 200, replace=False)]
    for irrep in wreath_irreps(m):
        for g, h in pairs:
            np.testing.assert_allclose(irrep.matrix(multiply(g, h)),
                                       irrep.matrix(g) @ irrep.matrix(h), atol=2e-14)


def test_regular_representation_and_projector_overlaps():
    m = 2
    elements = group_elements(m)
    for g, h in product(elements, repeat=2):
        np.testing.assert_allclose(regular_matrix(m, multiply(g, h)),
                                   regular_matrix(m, g) @ regular_matrix(m, h))
    single = [(np.eye(8) + regular_matrix(m, h)) / 2 for h in hidden_involutions(m)]
    for t in (1, 2, 3):
        ps = [tensor_product([p] * t) for p in single]
        for s, u in product(range(2), repeat=2):
            expected = 8 ** t / (2 ** t if s == u else 4 ** t)
            assert np.trace(ps[s] @ ps[u]) == pytest.approx(expected)


@pytest.mark.parametrize("m,copies", [(1, 1), (1, 3), (2, 1), (2, 2), (3, 1)])
def test_fourier_aggregation_matches_independent_regular_pgm(m, copies):
    fourier = analyze(m, copies)
    dense = dense_reference(m, copies)
    for name in ("nontrivial_pgm_identification_success", "raw_stack_acceptance",
                 "binary_equal_prior_pgm_success", "binary_equal_prior_helstrom_success",
                 "binary_purity_distance", "frame_rank"):
        assert fourier[name] == pytest.approx(dense[name], abs=2e-12)
    assert dense["effect_completeness_error"] < 2e-12
    assert dense["mixture_trace"] == pytest.approx(1)
    np.testing.assert_allclose(dense["candidate_identification_successes"],
                               dense["nontrivial_pgm_identification_success"], atol=2e-12)


@pytest.mark.parametrize("m,copies", [(2, 1), (2, 3), (2, 6), (3, 1), (3, 2), (3, 3)])
def test_aggregate_normalizations_and_bounds(m, copies):
    stats = analyze(m, copies)
    assert stats["complete_fourier_coverage"]
    assert stats["covered_dimension_fraction"] == 1
    assert stats["ordered_irrep_tuples"] == stats["fourier_irrep_count"] ** copies
    assert stats["candidate_trace_normalization_error"] < 2e-12
    assert stats["frame_trace_relative_error"] < 2e-12
    assert stats["frame_second_moment_relative_error"] < 2e-12
    assert stats["binary_purity_formula_relative_error"] < 2e-12
    assert stats["raw_acceptance_formula_error"] < 2e-12
    assert stats["discarded_mixture_weight"] < 2e-12
    success = stats["nontrivial_pgm_identification_success"]
    assert 1 / factorial(m) - 2e-12 <= success <= stats["identification_dimension_upper_bound"] + 2e-12
    assert success >= stats["identification_pgm_lower_bound"] - 2e-12
    assert stats["bulk_low_mixture_weight"] <= stats["bulk_low_weight_upper_bound"] + 2e-12
    assert stats["bulk_high_mixture_weight"] <= stats["bulk_high_weight_upper_bound"] + 2e-12
    assert stats["bulk_retained_mixture_weight"] >= -2e-12
    assert 0.5 <= stats["binary_equal_prior_pgm_success"] <= stats["binary_equal_prior_helstrom_success"] + 2e-12
    assert stats["binary_equal_prior_helstrom_success"] <= 1 + 2e-12
    assert stats["binary_equal_prior_helstrom_success"] <= stats["binary_helstrom_purity_upper_bound"] + 2e-12
    assert stats["frame_max_eigenvalue"] == pytest.approx(factorial(m))
    assert stats["stack_max_singular_value"] == pytest.approx(1)


def test_one_copy_m2_exact_values_and_support_kernel():
    stats = analyze(2, 1)
    assert stats["raw_stack_acceptance"] == pytest.approx(3 / 4)
    assert stats["nontrivial_pgm_identification_success"] == pytest.approx(3 / 4)
    assert stats["frame_support_fraction"] == pytest.approx(3 / 4)
    assert stats["frame_min_positive_eigenvalue"] == pytest.approx(1)
    assert stats["frame_max_eigenvalue"] == pytest.approx(2)
    assert stats["binary_equal_prior_pgm_success"] == pytest.approx(7 / 12)
    assert stats["binary_equal_prior_helstrom_success"] == pytest.approx(5 / 8)


def test_mixture_of_tensor_powers_is_not_tensor_power_of_mixture():
    states = [(np.eye(8) + regular_matrix(2, h)) / 8 for h in hidden_involutions(2)]
    correct = sum(np.kron(rho, rho) for rho in states) / 2
    incorrect = np.kron(sum(states) / 2, sum(states) / 2)
    assert np.linalg.norm(correct - incorrect) > 0.05
    assert np.trace(correct) == pytest.approx(1)


def test_dimension_guards_and_invalid_parameters():
    with pytest.raises(ValueError, match="no sectors"):
        analyze(4, 3, max_block_dimension=512)
    with pytest.raises(ValueError, match="entry guard"):
        analyze(6, 1)
    with pytest.raises(ValueError, match="dimension guard"):
        dense_reference(3, 2)
    for m, copies in ((0, 1), (2, 0), (-1, 2), (True, 1)):
        with pytest.raises(ValueError):
            analyze(m, copies)
    with pytest.raises(ValueError):
        analyze(2, 1, spectral_tolerance=0)
    with pytest.raises(ValueError):
        analyze(2, 1, bulk_lower=2, bulk_upper=1)
    with pytest.raises(ValueError):
        raw_acceptance(0, 1)
    with pytest.raises(ValueError):
        identification_dimension_bound(2, 0)


def test_analytic_tradeoff_values():
    assert raw_acceptance(24, 5) == pytest.approx((1 + 23 / 32) / 24)
    assert identification_dimension_bound(24, 4) == pytest.approx(2 / 3)
    assert identification_dimension_bound(24, 5) == 1


@pytest.mark.parametrize("m", [2, 3, 4])
def test_one_copy_frame_spectrum_formula(m):
    n = factorial(m)
    hypotheses = hidden_involutions(m)
    for irrep in wreath_irreps(m):
        frame = sum((np.eye(irrep.degree) + irrep.matrix(h)) / 2 for h in hypotheses)
        if irrep.sign:
            # The underlying S_m irrep has degree sqrt(wreath degree).
            expected = n / 2 * (1 + irrep.sign / np.sqrt(irrep.degree))
        else:
            expected = n / 2
        np.testing.assert_allclose(frame, expected * np.eye(irrep.degree), atol=3e-13)


def test_overlapping_subset_class_averages_do_not_commute():
    # Three copies of the unequal irrep ((3),(2,1)), dimension 4 each.
    irrep = wreath_irreps(3)[0]
    assert irrep.left == (3,) and irrep.right == (2, 1) and irrep.degree == 4
    left = subset_class_average(3, (0, 0, 0), (0, 1))
    right = subset_class_average(3, (0, 0, 0), (1, 2))
    np.testing.assert_allclose(left, left.T, atol=2e-14)
    np.testing.assert_allclose(right, right.T, atol=2e-14)
    commutator = left @ right - right @ left
    assert commutator[1, 38] == pytest.approx(1 / 4)
    assert np.linalg.norm(commutator, 2) == pytest.approx(1 / 2)
    assert np.linalg.norm(commutator, "fro") == pytest.approx(2)
    # The witness is sparse and has only rational quarter entries.
    np.testing.assert_allclose(4 * commutator, np.round(4 * commutator), atol=2e-14)


def test_class_average_subset_validation_and_empty_identity():
    np.testing.assert_allclose(subset_class_average(3, (0, 0), ()), np.eye(16))
    with pytest.raises(ValueError):
        subset_class_average(3, (), ())
    with pytest.raises(ValueError):
        subset_class_average(3, (0, 0), (0, 0))
    with pytest.raises(ValueError):
        subset_class_average(3, (0, 0), (2,))
    with pytest.raises(ValueError, match="dimension guard"):
        subset_class_average(3, (0, 0, 0), (0, 1), max_block_dimension=32)
