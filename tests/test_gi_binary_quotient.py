"""Signed-state fusion and all-outcome binary-factor peeling checks."""

from itertools import permutations, product
from math import factorial
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_binary_quotient import (  # noqa: E402
    analyze, binary_child_instrument, binary_pair_transform, dense_fusion_reference,
    fuse_signed_states, signed_coset_state, zero_xor_subset,
)


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("first,second", [(1, 1), (1, -1), (-1, -1), (0, 1), (0.3, -0.7)])
def test_signed_and_noisy_coset_state_fusion(m, first, second):
    for s in permutations(range(1, m + 1)):
        output = fuse_signed_states(m, signed_coset_state(m, s, first), signed_coset_state(m, s, second))
        expected = signed_coset_state(m, s, first * second)
        np.testing.assert_allclose(output, expected, atol=2e-14)
        assert np.trace(output) == pytest.approx(1)


@pytest.mark.parametrize("m", [1, 2])
def test_fusion_matches_independent_permutation_unitary_on_arbitrary_states(m):
    # Complex generic density matrices check the channel, not just its promised inputs.
    size = 2 * factorial(m) ** 2
    rng = np.random.default_rng(20261202 + m)
    states = []
    for _ in range(2):
        matrix = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
        state = matrix @ matrix.conj().T
        states.append(state / np.trace(state))
    actual = fuse_signed_states(m, states[0], states[1])
    independent = dense_fusion_reference(m, states[0], states[1])
    np.testing.assert_allclose(actual, independent, atol=2e-14)
    assert np.trace(actual) == pytest.approx(1)
    assert np.linalg.eigvalsh(actual)[0] > -2e-14


def test_different_hidden_involutions_fuse_to_null():
    first = signed_coset_state(2, (1, 2), -1)
    second = signed_coset_state(2, (2, 1), -1)
    np.testing.assert_allclose(fuse_signed_states(2, first, second), np.eye(8) / 8, atol=2e-14)


@pytest.mark.parametrize("bits", [0, 1, 2, 3])
def test_every_b_plus_one_syndrome_list_has_a_nonempty_zero_xor_subset(bits):
    for syndromes in product(range(1 << bits), repeat=bits + 1):
        indices = zero_xor_subset(syndromes, bits)
        assert indices and len(set(indices)) == len(indices)
        combined = 0
        for i in indices:
            combined ^= syndromes[i]
        assert combined == 0
    assert zero_xor_subset(tuple(1 << i for i in range(bits)), bits) is None


@pytest.mark.parametrize("bits", [0, 1, 2, 3])
def test_binary_instrument_basis_and_translation_characters(bits):
    h = 1 << bits
    transform = binary_pair_transform(bits)
    np.testing.assert_allclose(transform @ transform.T, np.eye(h * h), atol=2e-14)
    for hidden in range(h):
        translation = np.zeros((h * h, h * h))
        for u, v in product(range(h), repeat=2):
            translation[(u ^ hidden) * h + (v ^ hidden), u * h + v] = 1
        expected = np.diag([(-1) ** ((ell & hidden).bit_count() % 2)
                            for ell in range(h) for _ in range(h)])
        np.testing.assert_allclose(transform @ translation @ transform.T, expected, atol=2e-14)


@pytest.mark.parametrize("m,bits", [(1, 0), (2, 1), (2, 2), (3, 1), (3, 2)])
def test_all_hidden_and_null_branches_peel_to_the_same_child_state(m, bits):
    result = analyze(m, bits)
    json.dumps(result, allow_nan=False)
    assert result["input_states_per_output"] == bits + 1
    assert result["accepted_outcome_probability"] == 1
    assert result["max_fusions"] <= bits
    assert result["checked_conditional_branches"] == factorial(m) * 2 ** (bits * (bits + 2))
    for key in ("binary_transform_orthogonality_error", "uniform_outcome_probability_error",
                "conditional_signed_state_error", "conditional_null_state_error",
                "all_hidden_output_branches_error", "all_null_output_branches_error"):
        assert result[key] < 3e-13


def test_outcome_dependent_selection_and_fresh_disjoint_blocks():
    m, bits, hidden_s, hidden_t = 2, 2, (2, 1), 3
    outcomes = binary_child_instrument(m, bits, hidden_s, hidden_t)
    null_outcomes = binary_child_instrument(m, bits, hidden_s, hidden_t, null=True)
    outputs, null_outputs = [], []
    for syndromes in ((1, 2, 3), (3, 3, 1)):
        indices = zero_xor_subset(syndromes, bits)
        output = outcomes[syndromes[indices[0]]][1]
        null_output = null_outcomes[syndromes[indices[0]]][1]
        for index in indices[1:]:
            output = fuse_signed_states(m, output, outcomes[syndromes[index]][1])
            null_output = fuse_signed_states(m, null_output, null_outcomes[syndromes[index]][1])
        outputs.append(output)
        null_outputs.append(null_output)
    assert len(zero_xor_subset((1, 2, 3), bits)) == 3
    assert len(zero_xor_subset((3, 3, 1), bits)) == 2
    expected = signed_coset_state(m, hidden_s)
    np.testing.assert_allclose(np.kron(*outputs), np.kron(expected, expected), atol=2e-14)
    np.testing.assert_allclose(np.kron(*null_outputs), np.eye(64) / 64, atol=2e-14)


def test_positive_coset_output_is_not_a_clean_environment_reset_claim():
    # A signed input has entropy log(|G|/2); two independent such inputs
    # generally require a nontrivial environment after producing one output.
    state = signed_coset_state(2, (2, 1), -1)
    output = fuse_signed_states(2, state, state)
    assert np.linalg.matrix_rank(np.kron(state, state), tol=1e-12) == 16
    assert np.linalg.matrix_rank(output, tol=1e-12) == 4
    # Unitary decoding to output plus a reset pure environment would preserve
    # rank, so the reduced channel identity cannot imply that stronger claim.


def test_invalid_inputs_and_guards():
    with pytest.raises(ValueError):
        signed_coset_state(2, (1, 1))
    with pytest.raises(ValueError):
        signed_coset_state(2, (1, 2), 1.1)
    with pytest.raises(ValueError):
        signed_coset_state(2, (True, 2))
    with pytest.raises(ValueError, match="guard"):
        signed_coset_state(10, tuple(range(1, 11)))
    with pytest.raises(ValueError):
        zero_xor_subset((4,), 2)
    with pytest.raises(ValueError):
        zero_xor_subset((True,), 2)
    with pytest.raises(ValueError, match="guard"):
        binary_pair_transform(6)
    with pytest.raises(ValueError, match="guard"):
        dense_fusion_reference(3, np.eye(72) / 72, np.eye(72) / 72)
    with pytest.raises(ValueError):
        binary_child_instrument(2, 1, (1, 2), 2)
    with pytest.raises(ValueError, match="guard"):
        binary_child_instrument(3, 2, (1, 2, 3), 0, max_dimension=100)
    with pytest.raises(ValueError, match="guard"):
        analyze(2, 3)
    with pytest.raises(ValueError, match="guard"):
        analyze(10, 0)
    with pytest.raises(ValueError, match="guard"):
        dense_fusion_reference(10, np.eye(1), np.eye(1))
