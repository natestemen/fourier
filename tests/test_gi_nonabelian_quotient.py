"""Exact fixed-subset filters and the scope of the centralizer shortcut."""

from fractions import Fraction
from math import factorial, isfinite
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_nonabelian_quotient import (  # noqa: E402
    analyze, analytic_dimensions, anchor_scalar_basis, centralizer_reference,
    coordinate_permutation, coordinate_reference, filter_channel_reference,
)


def rational(record):
    return Fraction(record["numerator"], record["denominator"])


@pytest.mark.parametrize("m,copies", [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1), (4, 1)])
def test_independent_common_eigenspace_intersections(m, copies):
    result = analyze(m, copies)
    json.dumps(result, allow_nan=False)
    assert result["coordinate_check"]["coordinate_bijection"]
    assert result["coordinate_check"]["action_mismatches"] == 0
    assert result["max_action_factorization_error"] < 3e-12
    assert result["scalar_basis_orthogonality_error"] < 3e-12
    for sector in result["intersections"].values():
        assert sector["rank"] == sector["expected_rank"]
        assert sector["projector_error"] < 3e-11
        assert sector["eigenrelation_error"] < 3e-11
    assert result["intersections"]["constant_plus"]["rank"] == result["full_common_plus_rank"]
    assert result["intersections"]["constant_minus"]["rank"] == result["full_common_minus_rank"]
    assert result["measured_constant_filter_probability"] == pytest.approx(float(rational(result["constant_filter_probability"])))
    assert result["measured_scalar_filter_probability"] == pytest.approx(float(rational(result["scalar_filter_probability"])))


def test_s3_two_copy_coordinates_without_allocating_dense_action_matrices():
    result = coordinate_reference(3, 2)
    assert result["basis_states"] == 1296
    assert result["action_checks"] == 7776
    assert result["coordinate_bijection"]
    assert result["action_mismatches"] == 0
    with pytest.raises(ValueError, match="dimension guard"):
        analyze(3, 2)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_constant_anchor_basis_is_uniform_on_parity_product_fibers(m):
    basis = anchor_scalar_basis(m)
    even = (basis[:, 0] + basis[:, 1]) / np.sqrt(2)
    odd = (basis[:, 0] - basis[:, 1]) / np.sqrt(2)
    assert np.count_nonzero(np.abs(even) > 1e-14) == factorial(m) ** 2 // 2
    assert np.count_nonzero(np.abs(odd) > 1e-14) == factorial(m) ** 2 // 2
    np.testing.assert_allclose(np.sort(even), np.sort(odd), atol=2e-14)
    assert np.dot(even, odd) == pytest.approx(0, abs=2e-14)
    assert np.linalg.norm(even) == pytest.approx(1)


@pytest.mark.parametrize("m,copies", [(1, 1), (2, 1), (2, 2), (2, 3), (3, 1)])
def test_measure_swap_sign_correct_hidden_state_and_preserve_null(m, copies):
    result = filter_channel_reference(m, copies)
    for key in ("corrected_hidden_state_error", "corrected_null_state_error", "outcome_probability_error"):
        assert result[key] < 3e-13
    expected = 1 if m == 1 else 2 / factorial(m) ** 2
    assert result["total_acceptance_probability"] == pytest.approx(expected)
    if m >= 2 and copies >= 2:
        assert {b["relative_swap_sign"] for b in result["known_phase_branches"]} == {-1, 1}


@pytest.mark.parametrize("m", [2, 3, 10, 50, 100, 200])
def test_large_factorial_formulas_need_no_group_enumeration(m):
    first, third = analytic_dimensions(m, 1), analytic_dimensions(m, 3)
    n = factorial(m)
    assert first["anchor_common_plus_rank"] == 2
    assert first["anchor_common_minus_rank"] == 0
    assert third["constant_union_rank"] == 2 * n ** 4
    assert third["scalar_union_rank"] == 4 * n ** 4
    assert third["full_common_plus_rank"] + third["full_common_minus_rank"] == third["constant_union_rank"]
    assert rational(first["constant_filter_probability"]) == rational(third["constant_filter_probability"]) == Fraction(2, n * n)
    assert rational(third["scalar_filter_probability"]) == Fraction(4, n * n)
    assert isfinite(third["constant_filter_log2_probability"])
    # The rational survives even when its floating representation underflows.
    if m == 200:
        assert third["constant_filter_probability"]["floating_value"] == 0
        assert rational(third["constant_filter_probability"]) > 0


@pytest.mark.parametrize("m,orbit,collision,conditional", [(3, 18, Fraction(7, 18), Fraction(3, 7)),
                                                         (4, 288, Fraction(73, 288), Fraction(12, 73))])
def test_small_centralizer_checks(m, orbit, collision, conditional):
    result = centralizer_reference(m)
    json.dumps(result, allow_nan=False)
    assert result["pair_orbit_sizes"] == [orbit, orbit]
    assert result["all_orbits_have_fixed_product_parity"]
    assert result["preserved_pair_count_independent_of_hidden"]
    assert rational(result["equal_class_probability"]) == collision
    assert rational(result["full_relative_measurement_coherence_probability"]) == Fraction(1, factorial(m))
    assert rational(result["conditional_equal_class_coherence_probability"]) == conditional
    assert result["single_pair_conjugacy_counterexample"] is not None
    for record in result["classes"]:
        assert record["size"] * record["centralizer_order"] == factorial(m)
        assert rational(record["within_class_coherence_probability"]) == Fraction(record["centralizer_order"], factorial(m))


def test_early_guards_and_invalid_inputs():
    for m, copies in ((0, 1), (2, 0), (True, 1)):
        with pytest.raises(ValueError):
            analytic_dimensions(m, copies)
    with pytest.raises(ValueError, match="guard"):
        analyze(10, 1)
    with pytest.raises(ValueError, match="guard"):
        anchor_scalar_basis(10)
    with pytest.raises(ValueError, match="guard"):
        coordinate_permutation(10, 1)
    with pytest.raises(ValueError, match="guard"):
        coordinate_reference(10, 1)
    with pytest.raises(ValueError, match="guard"):
        centralizer_reference(10)
    with pytest.raises(ValueError, match="guard"):
        filter_channel_reference(10, 1)
    with pytest.raises(ValueError):
        analyze(2, 1, spectral_tolerance=0)
