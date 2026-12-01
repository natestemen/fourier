"""Independent checks of the decision-only missing-harmonic subspace probe."""

from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_decision_probe import (  # noqa: E402
    MissingHarmonicProjectors, analyze, dense_reference, missing_harmonic_projector,
    subset_sum_trace_formulas,
)
from gi_pgm_probe import (  # noqa: E402
    group_elements, hidden_involutions, regular_matrix, tensor_product,
)


def direct_character(g, mode):
    """Independent permutation-sign formula, using determinants."""
    a, b, flip = g
    first = (-1) ** flip
    if mode == "swap" or len(a) == 1:
        return first
    sign_a = round(np.linalg.det(np.eye(len(a))[np.array(a) - 1]))
    sign_b = round(np.linalg.det(np.eye(len(b))[np.array(b) - 1]))
    return first * (1 + sign_a * sign_b)


@pytest.mark.parametrize("mode", ["swap", "both"])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_singleton_character_orthogonality_and_empty_subset(m, mode):
    factory = MissingHarmonicProjectors(m, missing_characters=mode)
    elements = group_elements(m)
    rank = 0
    for label, irrep in enumerate(factory.irreps):
        expected = sum(direct_character(g, mode) * irrep.matrix(g) for g in elements) / len(elements)
        value = factory.subset((label,), (0,))
        np.testing.assert_allclose(value, expected, atol=2e-14)
        np.testing.assert_allclose(factory.subset((label,), ()), np.zeros_like(value), atol=2e-14)
        rank += round(np.trace(value))
    assert rank == (2 if mode == "both" and m >= 2 else 1)


@pytest.mark.parametrize("mode", ["swap", "both"])
def test_embedded_subset_projectors_match_direct_group_average(mode):
    m = 3
    # No register itself carries a missing character: candidate projectors
    # are nonzero, so the annihilation check is not vacuous.
    labels = (0, 5, 0)
    factory = MissingHarmonicProjectors(m, missing_characters=mode)
    irreps = tuple(factory.irreps[i] for i in labels)
    elements = group_elements(m)
    hypotheses = hidden_involutions(m)
    for active in ((), (0,), (1,), (2,), (0, 1), (2, 0), (1, 2), (0, 1, 2)):
        expected = sum(direct_character(g, mode) * tensor_product(
            irrep.matrix(g) if j in active else np.eye(irrep.degree)
            for j, irrep in enumerate(irreps)) for g in elements) / len(elements)
        k = factory.subset(labels, active)
        np.testing.assert_allclose(k, expected, atol=2e-14)
        np.testing.assert_allclose(k, k.T, atol=2e-14)
        np.testing.assert_allclose(k @ k, k, atol=2e-14)
        for h in hypotheses:
            q = tensor_product((np.eye(irrep.degree) + irrep.matrix(h)) / 2 for irrep in irreps)
            assert np.trace(q) > 0
            np.testing.assert_allclose(k @ q, np.zeros_like(k), atol=2e-14)


@pytest.mark.parametrize("m,t", [(1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("mode", ["swap", "both"])
def test_fourier_matches_independent_regular_representation(m, t, mode):
    fourier = analyze(m, t, missing_characters=mode)
    dense = dense_reference(m, t, missing_characters=mode)
    assert fourier["frame_kernel_rank"] == dense["frame_kernel_rank"]
    for f, d in zip(fourier["families"], dense["families"]):
        for key in d:
            assert f[key] == pytest.approx(d[key], abs=2e-12)


@pytest.mark.parametrize("m,t", [(1, 3), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3)])
@pytest.mark.parametrize("mode", ["swap", "both"])
def test_complete_coverage_moments_and_one_sided_support(m, t, mode):
    result = analyze(m, t, missing_characters=mode)
    g = 2 * factorial(m) ** 2
    c = result["missing_character_count"]
    assert result["complete_fourier_coverage"]
    assert result["covered_dimension_fraction"] == 1
    previous_rank = 0
    for family in result["families"]:
        assert family["null_mean_formula_error"] < 2e-12
        assert family["null_second_moment_formula_error"] < 2e-12
        assert abs(family["mixture_false_positive"]) < 2e-12
        assert family["max_annihilation_frobenius"] < 2e-12
        assert family["max_support_annihilation_frobenius"] < 2e-12
        assert family["max_kernel_leakage_frobenius"] < 2e-12
        assert previous_rank <= family["rank"] <= result["frame_kernel_rank"]
        previous_rank = family["rank"]
        assert family["normalized_stack_null_acceptance"] == pytest.approx(c / g)
        assert family["analytic"]["null_support_fraction_lower_bound"] <= family["null_detection_probability"] + 2e-12
        assert family["null_detection_probability"] <= min(1, c * family["subset_count"] / g) + 2e-12
        assert family["normalized_max_eigenvalue"] <= 1 + 2e-12
        assert family["discarded_positive_trace"] < 2e-12
    assert result["families"][0]["null_detection_probability"] == pytest.approx(1 - (1 - c / g) ** t)


def test_two_characters_exhaust_m2_kernel_but_not_m3_kernel():
    for t in range(1, 5):
        result = analyze(2, t)
        assert result["families"][-1]["rank"] == result["frame_kernel_rank"]
        assert result["families"][min(1, t - 1)]["rank"] == result["frame_kernel_rank"]
    result = analyze(3, 3)
    assert result["frame_kernel_fraction"] == pytest.approx(0.43829303840877915)
    assert result["families"][-1]["null_detection_probability"] == pytest.approx(0.18074845679012347)
    assert result["families"][-1]["fraction_of_available_kernel_detected"] < 0.42


def test_symmetric_weight_sums_do_not_commute():
    # Four copies of the unequal irrep ((3),(2,1)), degree four each.
    factory = MissingHarmonicProjectors(3)
    sums = factory.sums_by_weight((0, 0, 0, 0))
    commutator = sums[1] @ sums[2] - sums[2] @ sums[1]
    assert np.linalg.norm(commutator, "fro") == pytest.approx(sqrt(45) / 2)
    assert commutator[0, 85] == pytest.approx(-3 / 8)


def test_character_reflection_uncomputes_group_ancilla():
    # An independent, explicit circuit-matrix check of W^dagger (I-2F) W.
    # W=controlled diagonal representation; input group ancilla is uniform.
    # No Fourier transform of the data registers appears in this identity.
    m = 2
    elements = group_elements(m)
    g = len(elements)
    d = g ** 2
    control = np.zeros((g * d, g * d))
    k = np.zeros((d, d))
    for index, element in enumerate(elements):
        matrix = regular_matrix(m, element)
        diagonal = np.kron(matrix, matrix)
        control[index * d:(index + 1) * d, index * d:(index + 1) * d] = diagonal
        k += ((-1) ** element[2] / g) * diagonal
    uniform_input = np.kron(np.ones((g, 1)) / sqrt(g), np.eye(d))
    chi = np.array([(-1) ** element[2] for element in elements]) / sqrt(g)
    reflection = np.kron(np.eye(g) - 2 * np.outer(chi, chi), np.eye(d))
    actual = control.T @ (reflection @ (control @ uniform_input))
    expected = uniform_input @ (np.eye(d) - 2 * k)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
    np.testing.assert_allclose(actual.T @ actual, np.eye(d), atol=2e-14)


def test_trace_formulas_and_guards():
    formulas = subset_sum_trace_formulas(72, 7)
    assert formulas["null_mean"] == pytest.approx(7 / 72)
    assert formulas["null_variance"] == pytest.approx((7 / 72) * (71 / 72))
    assert formulas["null_support_fraction_lower_bound"] == pytest.approx(7 / 78)
    assert subset_sum_trace_formulas(72, 7, 2)["null_support_fraction_lower_bound"] == pytest.approx(7 / 42)
    with pytest.raises(ValueError, match="dimension guard"):
        analyze(3, 5)
    with pytest.raises(ValueError, match="count guard"):
        analyze(2, 5, max_subsets=10)
    with pytest.raises(ValueError, match="count guard"):
        analyze(3, 3, max_label_multisets=10)
    with pytest.raises(ValueError, match="entry guard"):
        analyze(6, 1)
    with pytest.raises(ValueError, match="dimension guard"):
        dense_reference(3, 2)
    for m, t in ((0, 1), (2, 0), (True, 1)):
        with pytest.raises(ValueError):
            analyze(m, t)
    with pytest.raises(ValueError):
        analyze(2, 1, spectral_tolerance=0)
    with pytest.raises(ValueError):
        analyze(2, 1, missing_characters="unknown")
    factory = MissingHarmonicProjectors(2)
    np.testing.assert_allclose(missing_harmonic_projector(2, (0, 0), (0, 1)),
                               factory.subset((0, 0), (0, 1)))
    for labels, active in (((), ()), ((0, 0), (0, 0)), ((0, 0), (2,)), ((99,), (0,))):
        with pytest.raises(ValueError):
            factory.subset(labels, active)
