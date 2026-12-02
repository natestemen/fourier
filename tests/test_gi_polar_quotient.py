"""Polar quotient, calibrated Grover amplitudes, and actual child states."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_polar_quotient import (  # noqa: E402
    analyze, calibration, child_channel_reference, dense_reference,
    grover_amplitude, scalar_audit, tiny_grover_reference,
)


@pytest.mark.parametrize("mass", [1, 2, 18, 288, 10 ** 6, 10 ** 1000])
def test_calibration_and_global_pointwise_bound_samples(mass):
    result = scalar_audit(mass)
    assert result["grover_iterations"] ** 2 >= mass
    assert (result["grover_iterations"] - 1) ** 2 < mass
    assert result["odd_degree"] == 2 * result["grover_iterations"] + 1
    assert result["dilution_bound_slack"] >= -2e-15
    assert result["calibration_error"] < 2e-15
    assert result["max_pointwise_bound_violation"] < 2e-11
    assert grover_amplitude(0., mass) == 0
    assert grover_amplitude(1., mass) == pytest.approx(1)
    if mass <= 10 ** 6:
        x = np.linspace(0, mass, 257)
        constants = calibration(mass)
        direct = np.sin(constants["odd_degree"] * np.arcsin(
            constants["dilution_coefficient"] * np.sqrt(x / mass)))
        np.testing.assert_allclose(grover_amplitude(x, mass), direct, atol=4e-13)


@pytest.mark.parametrize("m,copies", [(2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2)])
def test_fourier_blocks_match_independent_full_coordinate_projectors(m, copies):
    result, direct = analyze(m, copies), dense_reference(m, copies)
    for key in ("relative_gram_variance", "polar_squared_purification_distance",
                "grover_squared_purification_distance", "polar_good_probability", "grover_good_probability"):
        assert result[key] == pytest.approx(direct[key], abs=2e-11)
    for method in ("formal", "polar", "grover"):
        np.testing.assert_allclose(result[method + "_visibility_by_hidden"],
                                   direct[method + "_visibility_by_hidden"], atol=2e-11)


@pytest.mark.parametrize("m,copies", [(2, 1), (2, 4), (2, 6), (3, 2), (3, 3), (3, 4)])
def test_complete_moments_povm_normalization_and_promised_input_error(m, copies):
    result = analyze(m, copies)
    json.dumps(result, allow_nan=False)
    variance = result["relative_gram_variance_formula"]
    assert result["complete_coverage"]
    assert result["relative_gram_variance"] == pytest.approx(variance, abs=3e-12)
    assert result["frame_trace_formula_error"] < 3e-11
    assert result["frame_second_moment_formula_error"] < 3e-11
    assert result["formal_eigenrelation_error"] < 3e-11
    assert result["polar_effect_sum_error"] < 3e-10
    assert result["grover_effect_sum_error"] < 3e-10
    assert result["grover_failure_min_eigenvalue"] >= -3e-12
    assert result["discarded_positive_frame_weight"] < 3e-12
    assert result["pointwise_bound_max_violation"] < 3e-11
    assert result["polar_squared_purification_distance"] <= variance + 3e-12
    assert result["grover_squared_purification_distance"] <= 3 * variance + 3e-12
    np.testing.assert_allclose(result["formal_visibility_by_hidden"], 1, atol=3e-12)
    for method in ("polar", "grover"):
        visibility = np.array(result[method + "_visibility_by_hidden"])
        assert np.min(visibility) >= -1 - 3e-12
        assert np.max(visibility) <= 1 + 3e-12
        np.testing.assert_allclose(visibility, visibility[0], atol=3e-12)
    assert max(result["grover_trace_error_by_hidden"]) <= result["grover_trace_error_upper_bound"] + 3e-12


def test_independent_signed_two_projector_grover_circuit():
    result = tiny_grover_reference()
    assert result["unitary_error"] < 2e-13
    assert result["amplified_isometry_error"] < 2e-13
    assert result["good_amplitude_error"] < 2e-13
    assert result["grover_iterations"] == 2


@pytest.mark.parametrize("copies", [1, 2])
def test_full_joint_density_channel_and_null_output(copies):
    reference = child_channel_reference(copies)
    aggregate = analyze(2, copies)
    for method, result in reference["methods"].items():
        assert result["child_visibility_formula_error"] < 3e-13
        assert result["null_output_error"] < 3e-13
        assert result["trace_error"] < 3e-13
        np.testing.assert_allclose(result["hidden_trace_distances"],
                                   aggregate[method + "_trace_error_by_hidden"][0], atol=3e-13)


def test_s2_polar_is_exact_after_two_copies_but_compiler_has_failure():
    result = analyze(2, 4)
    np.testing.assert_allclose(result["polar_trace_error_by_hidden"], 0, atol=3e-13)
    assert result["grover_trace_error_by_hidden"][0] == pytest.approx(0.014096178201454812)
    assert result["grover_good_probability"] < 1
    assert result["grover_squared_purification_distance"] < 0.056


def test_invalid_parameters_and_early_guards():
    for m, copies in ((1, 1), (2, 0), (True, 1)):
        with pytest.raises(ValueError):
            analyze(m, copies)
    with pytest.raises(ValueError, match="guard"):
        analyze(3, 6)
    with pytest.raises(ValueError, match="guard"):
        analyze(2, 4, max_subsets=5)
    with pytest.raises(ValueError, match="guard"):
        dense_reference(3, 3)
    with pytest.raises(ValueError, match="guard"):
        child_channel_reference(2, max_dimension=100)
    for x in (-1, float("nan"), float("inf"), 3):
        with pytest.raises(ValueError):
            grover_amplitude(x, 2)
    with pytest.raises(ValueError):
        calibration(0)
