"""Nonprojector effects, unknown mixed inputs, and explicit error accounting."""

from fractions import Fraction
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_approximate_batch_lifting import (  # noqa: E402
    analyze_effects, effect_dilation, lifting_parameters,
)


@pytest.mark.parametrize("batches", [1, 2, 6, 252, 184756, 10 ** 30])
@pytest.mark.parametrize("error", [0.1, 1e-6, 1e-320])
def test_conditional_schedule_guarantees(batches, error):
    r = lifting_parameters(batches, error)
    assert r["false_positive_bound"] <= error
    assert r["false_negative_bound"] <= error
    assert r["schedule_length"] ** 2 >= 16 * batches
    eta = Fraction(r["required_null_acceptance_exact"])
    assert 81 * r["fresh_blocks"] * batches * eta == Fraction(str(error))
    assert r["max_dilation_calls"] == r["fresh_blocks"] * (2 * r["schedule_length"] - 1)


@pytest.mark.parametrize("seed", range(8))
def test_noncommuting_effects_on_pure_and_mixed_inputs(seed):
    rng = np.random.default_rng(seed)
    d = 4
    unitary, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    e0 = (unitary * [0.99, 0.98, 0.1, 0.0]) @ unitary.conj().T
    effects = [e0]
    for _ in range(2):
        u, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
        effects.append((u * rng.uniform(0, 0.1, d)) @ u.conj().T)
    for probabilities in ([1, 0, 0, 0], [0.4, 0.6, 0, 0]):
        state = (unitary * probabilities) @ unitary.conj().T
        r = analyze_effects(effects, state)
        assert r["completeness_error"] <= 1 / 16
        assert r["low_weight"] <= r["low_weight_bound"] + 1e-12
        assert r["hidden_trial_acceptance"] >= 3 / 32
        assert r["null_trial_acceptance"] <= r["null_amplification_bound"] + 1e-12
        assert r["dilation_unitarity_error"] < 1e-11
        assert r["max_amplification_effect_error"] < 1e-11


def test_nearly_perfect_effect_does_not_imply_operator_domination():
    # Completeness is only a state-specific promise, not rho <= E or a gap.
    angle = 0.1
    v = np.array([np.cos(angle), np.sin(angle)])
    e = np.outer(v, v)
    state = np.diag([1.0, 0.0])
    assert np.linalg.eigvalsh(e - state)[0] < 0
    r = analyze_effects([e], state)
    assert r["low_weight"] == pytest.approx(np.sin(angle) ** 2)
    assert r["low_weight"] <= r["low_weight_bound"]


def test_invalid_effects_and_allocation_guard():
    for effect in (np.diag([-0.1, 1]), np.diag([0.1, 1.1]), np.array([[0, 1], [0, 0]])):
        with pytest.raises(ValueError):
            effect_dilation(effect)
    for batches, error in [(0, 0.1), (True, 0.1), (1, 0), (1, 0.5)]:
        with pytest.raises(ValueError):
            lifting_parameters(batches, error)
    with pytest.raises(ValueError, match="guard"):
        analyze_effects([np.eye(10)], np.eye(10) / 10, max_dimension=10)
    with pytest.raises(ValueError, match="density"):
        analyze_effects([np.eye(2)], np.eye(2) * (0.5 + 1e-6))


def test_saved_large_resource_counts_are_exact_integers():
    report = json.loads((Path(__file__).resolve().parents[1] / "data" / "gi_image_reflection_audit.json").read_text())
    for row in report["parameters"]:
        assert isinstance(row["candidate_count"], int)
        assert row["candidate_count"] == factorial(row["m"])
        assert row["candidate_batches"] * row["subgroup_order"] == row["candidate_count"]
        assert row["max_stack_unitary_calls"] == row["fresh_blocks"] * (2 * row["random_schedule_length"] - 1)
