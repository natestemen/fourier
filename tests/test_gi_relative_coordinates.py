"""Exact coordinate identities and independent dense covariance checks."""

from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_relative_coordinates import (  # noqa: E402
    analyze, anchor_transform, diagonal_action, erasure_factor, from_relative, symmetric_fourier, to_relative,
)
from gi_pgm_probe import compose, group_elements, inverse  # noqa: E402


@pytest.mark.parametrize("m,copies", [(1, 3), (2, 1), (2, 2), (2, 3), (3, 1)])
def test_relative_coordinates_bijective_and_anchor_only_action(m, copies):
    elements = tuple(product(group_elements(m), repeat=copies))
    outputs = [to_relative(x) for x in elements]
    assert len(set(outputs)) == len(elements)
    for x, coordinates in zip(elements, outputs):
        assert from_relative(coordinates) == x
        for s in permutations(range(1, m + 1)):
            actual = to_relative(diagonal_action(x, s))
            assert actual == (compose(coordinates[0], inverse(s)), *coordinates[1:])


def test_nonabelian_multicopy_coordinates_on_random_valid_inputs():
    rng = np.random.default_rng(20261201)
    elements = group_elements(4)
    for _ in range(100):
        data = tuple(elements[i] for i in rng.integers(0, len(elements), 5))
        s = tuple(int(x) for x in rng.permutation(4) + 1)
        coordinates = to_relative(data)
        assert from_relative(coordinates) == data
        assert to_relative(diagonal_action(data, s)) == (
            compose(coordinates[0], inverse(s)), *coordinates[1:])


@pytest.mark.parametrize("m,copies", [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1)])
def test_anchor_twirl_and_every_label_moment(m, copies):
    result = analyze(m, copies)
    assert result["transform_unitarity_error"] < 1e-11
    assert result["full_twirl_reconstruction_error"] < 1e-11
    for b in result["blocks"]:
        assert b["twirl_block_error"] < 1e-11
        assert b["max_candidate_marginal_difference"] < 1e-11
        assert b["label_probability_null"] == pytest.approx(b["plancherel_probability"])
        assert b["label_probability_nontrivial"] == pytest.approx(b["plancherel_probability"])
        assert b["frame_trace"] == pytest.approx(b["frame_trace_formula"])
        assert b["frame_second_moment"] == pytest.approx(b["frame_second_moment_formula"])
        assert b["conditional_raw_stack_acceptance"] == pytest.approx(b["raw_stack_acceptance_formula"])
        assert b["multiplicity_support_fraction"] <= b["support_fraction_upper_bound"] + 1e-12
        assert b["explicit_factor_gram_error"] < 1e-11
        assert b["factor_column_norm_error"] < 1e-12
        assert b["factor_row_norm_error"] < 1e-12
        assert b["factor_gram_mean_squared_defect"] == pytest.approx(b["factor_gram_defect_formula"], abs=1e-12)
        assert b["factor_absolute_operator_norm"] >= b["factor_uniform_absolute_overlap"] - 1e-12
        assert b["factor_uniform_absolute_overlap"] >= b["factor_absolute_norm_lower_bound"] - 1e-12
        assert b["compressed_encoder_mean"] == pytest.approx(b["compressed_encoder_mean_formula"])
        assert b["compressed_encoder_second_moment"] == pytest.approx(b["compressed_encoder_second_moment_formula"])


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_dense_anchor_fourier_is_orthogonal(m):
    matrix, _ = symmetric_fourier(m)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(len(matrix)), atol=2e-14)


def test_guards():
    with pytest.raises(ValueError, match="guard"):
        anchor_transform(3, 2)
    with pytest.raises(ValueError):
        to_relative(())
    with pytest.raises(ValueError):
        from_relative(((1,), (), (), ()))
    with pytest.raises(ValueError):
        anchor_transform(0, 1)
    with pytest.raises(ValueError):
        symmetric_fourier(True)
    with pytest.raises(ValueError):
        erasure_factor(3, 1, (2, 1), subgroup_degree=4)


@pytest.mark.parametrize("m,copies,shape", [(2, 3, (2,)), (2, 2, (1, 1)), (3, 1, (2, 1)), (3, 1, (1, 1, 1))])
def test_partial_anchor_erasure_moment_and_tagged_isometry(m, copies, shape):
    from math import factorial
    for degree in range(1, m + 1):
        factor = erasure_factor(m, copies, shape, subgroup_degree=degree)
        gram = factor.T @ factor
        columns = factor.shape[1]
        np.testing.assert_allclose(np.sum(factor ** 2, axis=0), 1, atol=2e-14)
        np.testing.assert_allclose(np.sum(factor ** 2, axis=1), factorial(degree) / 2 ** copies, atol=2e-14)
        assert np.sum((gram - np.eye(columns)) ** 2) / columns == pytest.approx(
            (factorial(degree) - 1) / 2 ** copies, abs=2e-13)
        if degree == 1:
            np.testing.assert_allclose(gram, np.eye(columns), atol=2e-14)
