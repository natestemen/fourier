"""Product-batch support compression, normalization, and decoder channels."""

from math import factorial
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_product_batch_probe import (  # noqa: E402
    LocalFrames, analyze, analyze_block, copy_indices, dense_reference, pair_blocks,
    pair_involution, subgroup_restriction_reference,
)
from gi_pgm_probe import hidden_involutions  # noqa: E402


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_pair_irrep_multiplicities_and_involution_characters(m):
    blocks = pair_blocks(m)
    assert sum(b.degree * b.multiplicity for b in blocks) == factorial(m) ** 2
    for h in hidden_involutions(m):
        assert sum(b.multiplicity * np.trace(b.irrep.matrix(h)) for b in blocks) == pytest.approx(factorial(m))
    if m <= 3:
        for h in hidden_involutions(m):
            u = pair_involution(m, h[0])
            np.testing.assert_allclose(u, u.T)
            np.testing.assert_allclose(u @ u, np.eye(len(u)))


def test_flip_copy_isometry_and_projector_compression_identity():
    # Build the copying isometry independently from the two selected-index lists.
    factory_a, factory_b = LocalFrames(2), LocalFrames(2)
    a, b = factory_a.get((0, 0)), factory_b.get((0, 0))
    first, second = copy_indices(a["degrees"], b["degrees"])
    isometry = np.zeros((len(a["frame"]) * len(b["frame"]), len(first)))
    for column, (i, j) in enumerate(zip(first, second)):
        isometry[i * len(b["frame"]) + j, column] = 1
    np.testing.assert_allclose(isometry.T @ isometry, np.eye(len(first)))
    result = analyze_block(2, 2, (0, 0), (0, 0))
    compressed = isometry.T @ np.kron(a["support"], b["support"]) @ isometry
    assert np.linalg.norm(compressed @ compressed - compressed) > 0.1
    assert result["frame_compression_error"] < 2e-13
    assert result["support_error"] < 2e-13


@pytest.mark.parametrize("a,b,t", [(1, 2, 1), (2, 2, 1), (3, 2, 1)])
def test_fourier_aggregation_matches_independent_regular_reference(a, b, t):
    result = analyze(a, b, t)
    dense = dense_reference(a, b, t)
    for name in ("frame_rank", "compression_rank", "raw_compression_acceptance"):
        assert result[name] == pytest.approx(dense[name], abs=3e-12)
    assert dense["support_error"] < 3e-12
    assert dense["frame_compression_error"] < 3e-12


@pytest.mark.parametrize("a,b,t", [(2, 2, 2), (2, 2, 3), (3, 2, 2)])
def test_full_coverage_profile_identity_and_valid_mixed_input_bound(a, b, t):
    result = analyze(a, b, t)
    json.dumps(result, allow_nan=False)
    assert result["complete_fourier_coverage"]
    assert result["covered_dimension_fraction"] == 1
    assert result["frame_rank"] == result["compression_rank"]
    assert result["max_support_error"] < 3e-11
    assert result["max_frame_compression_error"] < 3e-11
    assert result["max_candidate_acceptance_trace_spread"] < 3e-11
    assert result["profile_formula_error"] < 3e-12
    assert result["acceptance_lower_bound"] - 3e-12 <= result["raw_compression_acceptance"]
    assert result["raw_compression_acceptance"] <= result["acceptance_rank_upper_bound"] + 3e-12
    assert result["acceptance_rank_upper_bound"] <= result["acceptance_group_order_upper_bound"] + 3e-12
    assert result["max_compression_projector_defect"] > 0.1
    assert result["compression_max_eigenvalue"] <= 1 + 3e-12
    for local in (result["local_a"], result["local_b"]):
        profile = np.array(local["acceptance_by_flip_mask"])
        assert profile[0] == pytest.approx(1)
        assert np.min(profile) >= -3e-12
        assert np.max(profile) <= 1 + 3e-12
        assert local["profile_sum_error"] < 3e-12


@pytest.mark.parametrize("t", [1, 2, 3])
def test_s2_product_has_exact_small_acceptance_despite_easy_joint_reflection(t):
    result = analyze(2, 2, t)
    q = 2 ** t
    assert result["raw_compression_acceptance"] == pytest.approx(1 / q + 1 / q ** 2 - 1 / q ** 3)
    np.testing.assert_allclose(result["local_a"]["acceptance_by_flip_mask"], [1] + [1 / q] * (q - 1), atol=2e-14)
    assert result["proposed_loewner_bound_min_eigenvalue"] > -3e-12


def test_noncommuting_frame_support_is_not_below_the_frame():
    # Pair-block index zero is the unequal ((3),(2,1)) wreath irrep for S3,
    # and unequal ((2),(1,1)) for S2.  All sectors are kept in this witness.
    result = analyze_block(3, 2, (0, 0), (0, 0))
    assert result["dimension"] == 256
    assert result["local_a_min_positive_eigenvalue"] == pytest.approx(3 / 4)
    assert result["proposed_loewner_bound_min_eigenvalue"] == pytest.approx(-1 / 8)
    assert result["compression_min_positive"] == pytest.approx(1 / 2)
    assert result["compression_max_eigenvalue"] == pytest.approx(1 / 2)
    assert result["rank"] == result["compression_rank"] == 240


@pytest.mark.parametrize("m,h", [(1, 1), (2, 1), (2, 2), (3, 2)])
def test_discard_only_coset_labels_gives_exact_subgroup_decoder_channel(m, h):
    result = subgroup_restriction_reference(m, h)
    json.dumps(result, allow_nan=False)
    assert result["source_dimension"] == result["coset_pair_dimension"] * result["target_dimension"]
    assert result["inside_cases"] == factorial(m)
    assert result["inside_cases"] + result["outside_cases"] == factorial(m) ** 2 // factorial(h)
    for key in ("coordinate_orthogonality_error", "inside_coset_state_error",
                "outside_maximally_mixed_error", "inside_spectator_factorization_error", "trace_error"):
        assert result[key] < 3e-13
    if h < m:
        assert result["outside_cases"] > 0


def test_guards_and_invalid_inputs():
    for a, b, t in ((0, 2, 1), (2, True, 1), (2, 2, 0)):
        with pytest.raises(ValueError):
            analyze(a, b, t)
    with pytest.raises(ValueError, match="guard"):
        analyze(3, 2, 3)
    with pytest.raises(ValueError, match="guard"):
        analyze(2, 2, 3, max_label_tuples=5)
    with pytest.raises(ValueError, match="guard"):
        dense_reference(3, 2, 2)
    with pytest.raises(ValueError):
        analyze(2, 2, 1, spectral_tolerance=0)
    with pytest.raises(ValueError):
        LocalFrames(2).get((99,))
    with pytest.raises(ValueError):
        subgroup_restriction_reference(3, 4)
    with pytest.raises(ValueError, match="guard"):
        subgroup_restriction_reference(4, 2)
