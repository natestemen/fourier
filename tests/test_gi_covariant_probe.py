"""Covariance, isotypic, and information-loss checks for the GI audit."""

from itertools import permutations
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_covariant_probe import (  # noqa: E402
    CovariantBlocks, analyze, analyze_block, dense_reference, local_seed_trace_ratio,
)
from gi_pgm_probe import (  # noqa: E402
    analyze as pgm_analyze, group_inverse, hidden_involutions, multiply, tensor_product,
)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_hidden_family_is_a_diagonal_subgroup_conjugacy_orbit(m):
    identity = tuple(range(1, m + 1))
    seed = (identity, identity, 1)
    for s, h in zip(permutations(identity), hidden_involutions(m)):
        k = (s, identity, 0)
        assert multiply(multiply(k, seed), group_inverse(k)) == h


@pytest.mark.parametrize("m,labels", [(1, (0, 1)), (2, (0, 0)), (3, (0, 0)), (3, (0, 5, 0))])
def test_covariant_frame_and_isotypic_projectors(m, labels):
    factory = CovariantBlocks(m)
    seed = factory.seed(labels)
    a = factory.frame(labels)
    actions = factory.diagonal_action(labels)
    projectors = factory.isotypic_projectors(labels, actions)
    for s, u in enumerate(actions):
        candidate = tensor_product(factory.candidate_local[i][s] for i in labels)
        np.testing.assert_allclose(u @ seed @ u.T, candidate, atol=3e-14)
        np.testing.assert_allclose(a @ u, u @ a, atol=3e-14)
    np.testing.assert_allclose(a, sum(u @ seed @ u.T for u in actions), atol=3e-14)
    np.testing.assert_allclose(sum(projectors), np.eye(len(a)), atol=3e-14)
    for i, p in enumerate(projectors):
        np.testing.assert_allclose(p.T, p, atol=3e-14)
        np.testing.assert_allclose(p @ p, p, atol=3e-14)
        np.testing.assert_allclose(p @ a, a @ p, atol=3e-14)
        for j, q in enumerate(projectors):
            if i != j:
                np.testing.assert_allclose(p @ q, np.zeros_like(p), atol=3e-14)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_character_identity_precludes_information_gain_from_diagonal_label(m):
    factory = CovariantBlocks(m)
    for label, irrep in enumerate(factory.irreps):
        seed = factory.candidate_local[label][0]
        ratio = local_seed_trace_ratio(irrep)
        for u in factory.diagonal_local[label]:
            # This identity still holds when Tr(U_s)=0; no division is performed.
            assert np.trace(u @ seed) == pytest.approx(ratio * np.trace(u), abs=3e-14)
    one_copy = analyze(m, 1)
    assert one_copy["nonscalar_sector_blocks"] == 0
    assert one_copy["remaining_multiplicity_gain"] == pytest.approx(0, abs=2e-14)


@pytest.mark.parametrize("m,t", [(1, 2), (2, 1), (2, 2), (3, 1)])
def test_fourier_aggregation_matches_full_regular_representation(m, t):
    result = analyze(m, t)
    dense = dense_reference(m, t)
    for key, value in dense.items():
        assert result[key] == pytest.approx(value, abs=3e-12)


@pytest.mark.parametrize("m,t", [(2, 3), (2, 4), (3, 2), (3, 3)])
def test_complete_comparison_and_scalar_mean_formula(m, t):
    result = analyze(m, t)
    previous_probe = pgm_analyze(m, t)
    assert result["complete_fourier_coverage"]
    assert result["covered_dimension_fraction"] == 1
    assert result["ordered_irrep_tuples"] == result["fourier_irrep_count"] ** t
    assert result["mixture_trace_error"] < 3e-12
    for key in ("max_twirl_residual_frobenius", "max_covariance_commutator_frobenius",
                "max_isotypic_completeness_frobenius", "max_isotypic_idempotence_frobenius",
                "max_sector_frame_mean_formula_error"):
        assert result[key] < 3e-12
    assert result["full_helstrom_success"] == pytest.approx(previous_probe["binary_equal_prior_helstrom_success"])
    assert result["frame_rank"] == previous_probe["frame_rank"]
    assert result["local_labels_helstrom_success"] == pytest.approx(result["local_and_diagonal_labels_helstrom_success"])
    assert result["gain_from_diagonal_label"] == pytest.approx(0, abs=3e-12)
    assert result["remaining_multiplicity_gain"] > 0
    assert 0.5 < result["local_labels_helstrom_success"] < result["full_helstrom_success"] <= 1
    assert result["local_labels_null_detection_probability"] == pytest.approx(result["local_labels_null_detection_formula"])
    assert result["joint_labels_null_detection_probability"] == pytest.approx(result["local_labels_null_detection_probability"])
    assert result["joint_labels_null_detection_probability"] < result["frame_kernel_fraction"]
    assert result["null_mass_in_threshold_crossing_sectors"] > 0
    assert result["null_mass_in_partial_support_sectors"] > 0
    assert result["null_mass_in_nonscalar_sectors"] <= 1
    assert result["nontrivial_mass_in_nonscalar_sectors"] <= 1 + 3e-12


def test_small_exact_nonscalar_multiplicity_witness():
    block = analyze_block(3, (0, 0))
    sector = next(s for s in block["sectors"] if s["shape"] == (3,))
    assert block["dimension"] == 16
    assert block["helstrom_frame_threshold"] == pytest.approx(3 / 2)
    assert block["frame_rank"] <= block["twirl_rank_upper_bound"]
    assert sector["irrep_degree"] == 1
    assert sector["isotypic_dimension"] == sector["multiplicity_dimension"] == 5
    assert sector["frame_rank"] == sector["multiplicity_frame_rank"] == 4
    np.testing.assert_allclose(sector["frame_eigenvalues"], [0, 1.5, 1.5, 1.5, 3], atol=2e-14)
    assert not sector["is_scalar"]
    assert sector["partial_support"]
    assert sector["crosses_helstrom_threshold"]
    assert sector["frame_scalar_mean"] == pytest.approx(1.5)
    assert sector["labels_helstrom_absolute_trace"] == pytest.approx(0, abs=3e-14)
    assert sector["full_helstrom_absolute_trace"] == pytest.approx(2)
    # In this sector the two hypotheses have equal outcome probabilities,
    # so equal conditional priors are also the actual posterior priors.
    assert 0.5 + sector["full_helstrom_absolute_trace"] / (4 * 5) == pytest.approx(0.6)


def test_m3_three_copy_decision_information_split():
    result = analyze(3, 3)
    assert result["full_helstrom_success"] == pytest.approx(0.7191465192043895)
    assert result["local_labels_helstrom_success"] == pytest.approx(0.6446009087791496)
    assert result["remaining_multiplicity_gain"] == pytest.approx(0.07454561042523988)
    assert result["fraction_full_advantage_retained_by_joint_labels"] < 2 / 3
    assert result["joint_labels_null_detection_probability"] == pytest.approx(0.08103995198902607)
    assert result["frame_kernel_fraction"] == pytest.approx(0.43829303840877915)


def test_invalid_parameters_and_complete_run_guards():
    for m, t in ((0, 1), (2, 0), (True, 1)):
        with pytest.raises(ValueError):
            analyze(m, t)
    with pytest.raises(ValueError, match="dimension guard"):
        analyze(3, 5)
    with pytest.raises(ValueError, match="count guard"):
        analyze(3, 3, max_label_multisets=5)
    with pytest.raises(ValueError, match="entry guard"):
        analyze(6, 1)
    with pytest.raises(ValueError, match="dimension guard"):
        dense_reference(3, 2)
    with pytest.raises(ValueError):
        analyze(2, 1, spectral_tolerance=0)
    factory = CovariantBlocks(2)
    for labels in ((), (100,), (True,)):
        with pytest.raises(ValueError):
            factory.frame(labels)
