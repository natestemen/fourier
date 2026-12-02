"""Exact-coordinate and independent leakage checks for subgroup-erasure images."""

from itertools import permutations
from math import factorial, sqrt
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_image_reflection_probe import (  # noqa: E402
    analyze, canonical_coset_representative, erasure_stage, image_projector,
    normal_form_matrices, restriction_branches,
)
from alternative_qft_probe import dimension, representation  # noqa: E402
from gi_pgm_probe import compose, inverse  # noqa: E402
from gi_relative_coordinates import erasure_factor  # noqa: E402


@pytest.mark.parametrize("m,h", [(2, 1), (3, 2), (4, 2), (4, 3)])
def test_canonical_right_cosets(m, h):
    for p in permutations(range(1, m + 1)):
        representative = canonical_coset_representative(p, h)
        internal = compose(inverse(representative), p)
        assert representative[h:] == p[h:]
        assert representative[:h] == tuple(sorted(p[:h]))
        assert internal[h:] == tuple(range(h + 1, m + 1))
        assert set(internal[:h]) == set(range(1, h + 1))
        assert compose(representative, internal) == p


@pytest.mark.parametrize("shape,h", [((2, 1), 2), ((3, 2), 2), ((3, 2), 3), ((3, 2, 1), 2)])
def test_young_restriction_includes_repeated_branches(shape, h):
    branches = restriction_branches(shape, h)
    indices = tuple(i for branch in branches for i in branch["old_indices"])
    assert sorted(indices) == list(range(dimension(shape)))
    for p in permutations(range(1, h + 1)):
        embedded = p + tuple(range(h + 1, sum(shape) + 1))
        actual = representation(shape, embedded)[np.ix_(indices, indices)]
        expected = np.zeros_like(actual)
        offset = 0
        for branch in branches:
            block = representation(branch["shape"], p)
            expected[offset:offset + len(block), offset:offset + len(block)] = block
            offset += len(block)
        np.testing.assert_allclose(actual, expected, atol=2e-14)
    if shape == (3, 2, 1):
        assert len(branches) > len(set(branch["shape"] for branch in branches))


@pytest.mark.parametrize("shape", [(3,), (2, 1), (1, 1, 1)])
def test_explicit_m3_s2_normal_form_and_image_projector(shape):
    matrices = normal_form_matrices(3, 1, shape, 2)
    original, left, right, target = matrices.original, matrices.row_change, matrices.column_change, matrices.target
    assert matrices.spectator_count == 9
    np.testing.assert_allclose(left @ left.T, np.eye(len(left)), atol=2e-14)
    np.testing.assert_allclose(right @ right.T, np.eye(len(right)), atol=2e-14)
    np.testing.assert_allclose(left @ original @ right.T, target, atol=2e-14)
    p, singulars = image_projector(original)
    q, target_singulars = image_projector(target)
    np.testing.assert_allclose(left @ p @ left.T, q, atol=3e-14)
    np.testing.assert_allclose(singulars, target_singulars, atol=2e-14)
    assert len(singulars) == 27 * dimension(shape)
    if shape == (2, 1):
        assert {branch["shape"] for branch in matrices.branches} == {(2,), (1, 1)}
        # A nontrivial Young-representation gauge is present; a plain
        # coordinate permutation cannot supply these sqrt(3)/2 entries.
        assert np.any(np.isclose(np.abs(left), sqrt(3) / 2))


@pytest.mark.parametrize("m,t,shape", [(1, 2, (1,)), (2, 1, (2,)), (2, 2, (1, 1)),
                                      (2, 3, (2,)), (3, 1, (2, 1))])
def test_reproducible_audit_moments_normal_forms_and_leakage(m, t, shape):
    result = analyze(m, t, shape)
    json.dumps(result, allow_nan=False)
    for form in result["normal_forms"]:
        for key in ("row_orthogonality_error", "column_orthogonality_error",
                    "factor_normal_form_error", "image_normal_form_error",
                    "singular_spectrum_error", "projector_idempotence_error"):
            assert form[key] < 3e-12
        assert form["gram_mean_squared_defect"] == pytest.approx(form["gram_defect_formula"], abs=3e-13)
        assert form["spectator_coset_tuples"] == (factorial(m) // factorial(form["subgroup_degree"])) ** (2 * t)
    for stage in result["stages"]:
        assert stage["stage_identity_error"] < 2e-14
        assert stage["merge_coisometry_error"] < 2e-14
        assert stage["flag_projector_error"] < 2e-14
        assert stage["commutator_operator_norm"] == pytest.approx(0.5)
        assert stage["unnormalized_gram_commutator_operator_norm"] == pytest.approx(stage["stage"] / 2)
        assert stage["invariant_leakage_operator_norm"] == pytest.approx(0.5)
        assert stage["flag_reflection_leakage_operator_norm"] == pytest.approx(1)


def test_exact_isometry_has_complete_flag_reflection_leakage():
    # Column order is (e,e), (e,tau), (tau,e), (tau,tau).
    previous, following, merge = erasure_stage(2, 1, (2,), 2)
    np.testing.assert_allclose(previous.T @ previous, np.eye(4), atol=2e-14)
    np.testing.assert_allclose(merge @ previous, following, atol=2e-14)
    p = previous @ previous.T  # exact isometry, no numerical support cutoff
    flag = merge.T @ merge / 2
    source = np.array([1, 0, 0, -1]) / sqrt(2)
    encoded = previous @ source
    reflected = (np.eye(8) - 2 * flag) @ encoded
    np.testing.assert_allclose(p @ encoded, encoded, atol=2e-14)
    np.testing.assert_allclose(p @ reflected, np.zeros(8), atol=2e-14)
    assert np.linalg.norm(encoded) == pytest.approx(1)
    assert np.linalg.norm(reflected) == pytest.approx(1)


def test_coset_merge_and_gram_identity_without_support_diagonalization():
    previous, following, merge = erasure_stage(3, 1, (2, 1), 3)
    independent = erasure_factor(3, 1, (2, 1), subgroup_degree=3)
    np.testing.assert_allclose(following, independent, atol=2e-14)
    np.testing.assert_allclose(previous.T @ merge.T @ merge @ previous,
                               following.T @ following, atol=2e-14)
    np.testing.assert_allclose(merge @ merge.T, 3 * np.eye(len(merge)), atol=2e-14)


def test_image_projector_zero_and_rank_deficiency():
    projector, singulars = image_projector(np.zeros((3, 2)))
    np.testing.assert_allclose(projector, np.zeros((3, 3)))
    assert len(singulars) == 0
    matrix = np.array([[1, 1], [0, 0], [0, 0]], dtype=float)
    projector, singulars = image_projector(matrix)
    np.testing.assert_allclose(projector, np.diag([1, 0, 0]), atol=2e-14)
    np.testing.assert_allclose(singulars, [sqrt(2)], atol=2e-14)


def test_invalid_parameters_and_allocation_guards():
    with pytest.raises(ValueError, match="guard"):
        analyze(3, 2, (2, 1))
    with pytest.raises(ValueError, match="guard"):
        normal_form_matrices(2, 3, (2,), 1, max_dimension=100)
    for m, t, shape in ((0, 1, ()), (2, 0, (2,)), (True, 1, (1,)), (3, 1, (2,))):
        with pytest.raises(ValueError):
            analyze(m, t, shape)
    with pytest.raises(ValueError):
        normal_form_matrices(3, 1, (2, 1), 4)
    with pytest.raises(ValueError):
        erasure_stage(3, 1, (2, 1), 1)
    with pytest.raises(ValueError):
        analyze(2, 1, (2,), spectral_tolerance=0)
