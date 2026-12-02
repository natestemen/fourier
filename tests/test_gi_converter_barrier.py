"""Weighted cancellation stacks and the linear-versus-quadratic Walsh gap."""

from fractions import Fraction
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_converter_barrier import (analyze, dense_reference, degree_lower_bound,
                                  parity_game_reference, signed_walsh_reference)  # noqa: E402


@pytest.mark.parametrize("m,copies,weights", [
    (2, 1, [1]), (2, 2, [0.1, 0.2, 0.7]), (2, 3, [0, 0, 0, 0, 0, 0, 1]),
    (3, 1, [1]), (3, 2, [0.05, 0.15, 0.8]),
])
def test_ordered_fourier_matches_independent_coordinate_projectors(m, copies, weights):
    result = analyze(m, copies, weights)
    direct = dense_reference(m, copies, weights)
    for key in ("raw_good_probability", "second_moment"):
        assert result[key] == pytest.approx(direct[key], abs=2e-12)
    for left, right in zip(result["amplified"], direct["amplified"]):
        assert left["good_probability"] == pytest.approx(right["good_probability"], abs=2e-11)
        np.testing.assert_allclose(left["visibility_by_hidden"], right["visibility_by_hidden"], atol=2e-11)


@pytest.mark.parametrize("m,copies,weights,dilution", [
    (2, 4, None, 1), (2, 3, [1, 0, 0, 0, 0, 0, 0], 1),
    (3, 2, [0, 0.3, 0.7], 0.4), (3, 3, [0.1, 0.2, 0, 0.3, 0, 0, 0.4], 1),
])
def test_trace_moments_and_physical_effect_bound(m, copies, weights, dilution):
    result = analyze(m, copies, weights, dilution=dilution)
    json.dumps(result, allow_nan=False)
    assert result["complete_coverage"]
    assert result["raw_trace_error"] < 4e-13
    assert result["second_moment_error"] < 4e-13
    assert result["raw_good_probability"] == pytest.approx(2 / factorial(m) ** 2)
    for method in result["amplified"]:
        assert method["effect_sum_error"] < 2e-10
        assert method["pointwise_bound_violation"] < 2e-12
        assert method["visibility_success_bound_violation"] < 2e-12
        assert method["success_bound_violation"] < 2e-12
    assert result["amplified"][0]["good_probability"] == pytest.approx(dilution ** 2 / result["mass"], abs=4e-13)


def test_reweighting_changes_spectrum_but_not_raw_mean():
    uniform = analyze(3, 2)
    concentrated = analyze(3, 2, [1, 0, 0])
    assert uniform["raw_good_probability"] == pytest.approx(concentrated["raw_good_probability"])
    assert uniform["second_moment"] < concentrated["second_moment"]
    assert abs(uniform["amplified"][1]["good_probability"] - concentrated["amplified"][1]["good_probability"]) > 0.01


@pytest.mark.parametrize("m", [2, 3])
def test_signed_walsh_projectors_lose_linear_correlation_when_squared(m):
    result = signed_walsh_reference(m)
    json.dumps(result, allow_nan=False)
    for hidden in result["results"]:
        assert hidden["oracle_projector_error"] < 2e-13
        assert hidden["linear_identity_error"] < 2e-13
        assert hidden["coherent_walsh_stack_error"] < 2e-13
        assert hidden["linear_correlation"] == pytest.approx(0.5)
        assert hidden["squared_coefficient_error"] < 2e-13
        assert hidden["branch_probability"] == pytest.approx(0.25)
        assert hidden["squared_coefficient_correlation"] == pytest.approx(0.)
        assert hidden["child_null_error"] < 2e-13
        assert hidden["child_trace_error"] == pytest.approx(0.5)
        assert hidden["pair_only_trace"] == factorial(m)
        assert hidden["pair_only_conditional_visibility"] == pytest.approx(1 / factorial(m))
        assert hidden["pair_child_probability"] == pytest.approx(0.25)
        assert hidden["pair_child_visibility"] == pytest.approx(1 / factorial(m))
        assert hidden["pair_child_formula_error"] < 2e-13
        np.testing.assert_allclose(hidden["pair_signed_operator_traces"], [1 + 1 / factorial(m), 1 - 1 / factorial(m)], atol=2e-13)
        np.testing.assert_allclose(hidden["pair_sign_probabilities"], [(1 + 1 / factorial(m)) / 2, (1 - 1 / factorial(m)) / 2], atol=2e-13)


@pytest.mark.parametrize("mass,delta", [(1, 0), (2, "1/10"), (18, Fraction(1, 8)), (288, 0.2),
                                        (factorial(100) ** 2 // 2, "1/100"), (10 ** 1000, "1/10")])
def test_exact_degree_lower_bound_and_strict_integer_rounding(mass, delta):
    result = degree_lower_bound(mass, delta)
    json.dumps(result, allow_nan=False)
    bound = Fraction(result["squared_degree_strict_lower_bound"])
    lower = result["integer_degree_lower_bound"]
    assert (lower - 1) ** 2 <= bound < lower ** 2
    odd = result["odd_degree_lower_bound"]
    assert odd % 2 == 1
    assert odd >= lower
    assert odd - 2 < lower
    assert bound == Fraction(49 * mass, 121) * Fraction(result["required_visibility"])


def test_exact_integer_square_boundary_remains_strict():
    result = degree_lower_bound(121, 0)
    assert result["squared_degree_strict_lower_bound"] == "49"
    assert result["integer_degree_lower_bound"] == 8
    assert result["odd_degree_lower_bound"] == 9


def test_invalid_weights_and_early_guards():
    for weights in ([1], [0.1, 0.2, 0.3], [-0.1, 0.2, 0.9], [float("nan"), 0, 1]):
        with pytest.raises(ValueError):
            analyze(2, 2, weights)
    for m, copies in ((100, 1), (2, 1000000), (True, 1), (2, 0)):
        with pytest.raises(ValueError):
            analyze(m, copies)
    with pytest.raises(ValueError, match="guard"):
        analyze(3, 2, max_label_tuples=40)
    with pytest.raises(ValueError, match="guard"):
        dense_reference(3, 3)
    with pytest.raises(ValueError, match="guard"):
        signed_walsh_reference(100000)
    for degrees in ((), (2,), (100003,)):
        with pytest.raises(ValueError):
            analyze(2, 1, degrees=degrees)
    for delta in (-0.1, 0.5, float("inf"), True):
        with pytest.raises(ValueError):
            degree_lower_bound(18, delta)


@pytest.mark.parametrize("m,copies", [(2, 1), (2, 2), (3, 1), (3, 2)])
@pytest.mark.parametrize("instrument", ["known_candidate", "basis_adaptive", "weighted_cancellation"])
def test_biased_sign_game_equals_actual_converter_error(m, copies, instrument):
    result = parity_game_reference(m, copies, instrument)
    json.dumps(result, allow_nan=False)
    assert result["prior_normalization_error"] < 3e-14
    assert result["effect_sum_error"] < 3e-13
    assert result["null_child_error"] < 3e-13
    assert result["null_game_mistake_probability"] == pytest.approx(0.5)
    order = factorial(m)
    assert result["prior_probabilities"][0] == pytest.approx(((1 + 1 / order) / 2) ** copies)
    assert result["prior_probabilities"][0] != pytest.approx(1 / 2 ** copies)
    if instrument == "basis_adaptive" and copies == 2:
        assert result["distinct_subsets"] == 3
    for hidden in result["hidden_results"]:
        assert hidden["conditional_state_normalization_error"] < 3e-13
        assert hidden["outcome_normalization_error"] < 3e-13
        assert hidden["minimum_joint_probability"] > -3e-13
        assert hidden["game_trace_error_discrepancy"] < 3e-13
        assert hidden["game_visibility_discrepancy"] < 3e-13
        assert hidden["child_formula_error"] < 3e-13
        if instrument == "weighted_cancellation":
            assert hidden["coefficient_visibility"] == pytest.approx(2 / order ** 2)
        if instrument == "known_candidate" and hidden["hidden"] == list(range(1, m + 1)):
            assert hidden["actual_child_trace_error"] < 3e-13


def test_parity_game_early_guards_and_invalid_instrument():
    for m, copies in ((1, 1), (True, 1), (1000000, 1), (2, 1000000), (3, 0)):
        with pytest.raises(ValueError):
            parity_game_reference(m, copies)
    with pytest.raises(ValueError, match="guard"):
        parity_game_reference(3, 2, max_dimension=100)
    with pytest.raises(ValueError, match="instrument"):
        parity_game_reference(2, 1, "unknown")
