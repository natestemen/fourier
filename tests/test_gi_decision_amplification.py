"""Actual-input and known-projector checks for the decision upper bound."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_decision_amplification import (  # noqa: E402
    decision_parameters, dense_trial_reference, grover_success, mixed_trial_success,
)
from gi_pgm_probe import hidden_involutions, regular_matrix  # noqa: E402


@pytest.mark.parametrize("m", [1, 2, 3, 5, 10, 20])
@pytest.mark.parametrize("error", [0.1, 0.01, 1e-6])
def test_resource_plan_has_both_errors_bounded(m, error):
    result = decision_parameters(m, error)
    assert result["false_positive_upper_bound"] <= error
    assert result["false_negative_upper_bound"] <= error
    assert result["random_schedule_length"] ** 2 >= 4 * result["candidate_count"]
    assert result["total_coset_states"] == result["fresh_blocks"] * result["copies_per_block"]


@pytest.mark.parametrize("n", [1, 2, 6, 24, 120, 720])
def test_scalar_schedule_bound_and_kernel(n):
    length = int(np.ceil(2 * np.sqrt(n)))
    points = np.unique(np.concatenate((np.geomspace(1 / (4 * n), 0.5, 401),
                                      np.linspace(0.5, 1, 401))))
    response = mixed_trial_success(points, length)
    assert np.min(response) >= 1 / 8 - 1e-12
    assert np.max(response) <= 1 + 1e-12
    assert mixed_trial_success(0, length) == 0
    assert mixed_trial_success(1, length) == pytest.approx(1)


@pytest.mark.parametrize("m,copies", [(2, 1), (2, 2), (2, 3), (3, 1)])
def test_actual_mixed_state_probabilities(m, copies):
    result = dense_trial_reference(m, copies)
    assert result["nontrivial_trial_acceptance"] >= 3 / 32
    assert result["null_trial_acceptance"] <= result["support_fraction"] + 1e-12
    assert result["hidden_low_spectral_weight"] <= 1 / 4 + 1e-12


def test_grover_uses_clean_ancilla_projector_not_unknown_input_reflection():
    # m=2,t=1: label dimension 2, flag dimension 2, data dimension 8.
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    selected = np.zeros((32, 32))
    for s, involution in enumerate(hidden_involutions(2)):
        for flag in (0, 1):
            start = (2 * s + flag) * 8
            selected[start:start + 8, start:start + 8] = (
                regular_matrix(2, involution) if flag else np.eye(8))
    flag_h = np.kron(np.eye(2), np.kron(h, np.eye(8)))
    unitary = flag_h @ selected @ flag_h @ np.kron(h, np.eye(16))
    source = np.eye(32)[:, :8]  # Known label=0 and flag=0; arbitrary data.
    target = np.zeros((32, 32))
    target[:8, :8] = np.eye(8)
    target[16:24, 16:24] = np.eye(8)
    source_reflection = 2 * source @ source.T - np.eye(32)
    target_reflection = 2 * target - np.eye(32)
    step = -unitary @ source_reflection @ unitary.T @ target_reflection
    raw_effect = source.T @ unitary.T @ target @ unitary @ source
    eigenvalues, eigenvectors = np.linalg.eigh(raw_effect)
    eigenvalues = np.clip(eigenvalues, 0, 1)
    columns = unitary @ source
    for iterations in range(6):
        effect = columns.T @ target @ columns
        expected = (eigenvectors * grover_success(eigenvalues, iterations)) @ eigenvectors.T
        np.testing.assert_allclose(effect, expected, atol=3e-13)
        columns = step @ columns


def test_invalid_inputs_and_dense_guard():
    for m, error in [(0, 0.1), (True, 0.1), (2, 0), (2, 0.5)]:
        with pytest.raises(ValueError):
            decision_parameters(m, error)
    with pytest.raises(ValueError):
        grover_success(-0.1, 1)
    with pytest.raises(ValueError):
        mixed_trial_success(0.1, 0)
    with pytest.raises(ValueError, match="guard"):
        dense_trial_reference(3, 2)


def test_subnormal_error_does_not_overflow_reciprocal():
    plan = decision_parameters(2, 1e-320)
    assert plan["fresh_blocks"] > 1000
    assert plan["false_positive_upper_bound"] <= 1e-320
    assert plan["false_negative_upper_bound"] <= 1e-320
