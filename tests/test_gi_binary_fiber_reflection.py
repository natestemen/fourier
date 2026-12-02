"""Exact binary algebra and independent dense image/batch projector checks."""

from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_binary_fiber_reflection import (  # noqa: E402
    affine_solution, batch_parameters, batch_reference, binary_image_reference,
    fiber_state, swap_coset,
)


@pytest.mark.parametrize("width,height", [(0, 1), (1, 3), (2, 2), (3, 2)])
def test_affine_solver_and_uniform_fibers_exhaustively(width, height):
    for rows in product(range(1 << width), repeat=height):
        for rhs in product((0, 1), repeat=height):
            expected = [x for x in range(1 << width)
                        if all((row & x).bit_count() % 2 == bit for row, bit in zip(rows, rhs))]
            solution = affine_solution(rows, rhs, width)
            state = fiber_state(rows, rhs, width)
            assert (solution is not None) == bool(expected)
            assert np.flatnonzero(state).tolist() == expected
            if expected:
                assert np.linalg.norm(state) == pytest.approx(1)
                np.testing.assert_allclose(state[expected], 1 / np.sqrt(len(expected)))
                assert len(expected) == 2 ** (width - solution[2])


@pytest.mark.parametrize("bits,copies,character", [(b, t, ell)
                         for b, t in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1)]
                         for ell in range(1 << b)])
def test_encoded_binary_image_reflection(bits, copies, character):
    result = binary_image_reference(bits, copies, character)
    assert result["fiber_projector_error"] < 2e-11
    assert result["reflection_square_error"] < 2e-11
    assert result["positive_spectrum_error"] < 2e-11
    assert result["image_rank"] == result["rank_from_spectrum"]
    assert result["smallest_positive_eigenvalue"] >= 1
    assert result["gram_defect"] == pytest.approx(result["gram_defect_formula"])


@pytest.mark.parametrize("m", range(1, 7))
def test_disjoint_swap_cosets_are_reversible_and_equal_sized(m):
    counts = {}
    for s in permutations(range(1, m + 1)):
        representative, word = swap_coset(s)
        restored = list(representative)
        for i in range(m // 2):
            if (word >> i) & 1:
                restored[2 * i], restored[2 * i + 1] = restored[2 * i + 1], restored[2 * i]
        assert tuple(restored) == s
        counts[representative] = counts.get(representative, 0) + 1
    assert set(counts.values()) == {1 << (m // 2)}


@pytest.mark.parametrize("m,copies", [(1, 2), (2, 1), (2, 2), (2, 3), (3, 1), (4, 1)])
def test_commuting_batches_and_actual_mixed_inputs(m, copies):
    r = batch_reference(m, copies, max_dimension=1200)
    assert r["binary_support_projector_error"] < 2e-11
    assert r["batch_conjugacy_error"] < 2e-11
    assert r["batch_rank"] == r["original_rank"]
    assert r["frame_minus_batches_min_eigenvalue"] > -2e-11
    assert -2e-12 < r["normalized_trace_defect"] <= r["trace_defect_upper_bound"] + 2e-12
    assert r["low_spectral_hidden_weight"] <= r["low_weight_upper_bound"] + 2e-12
    assert r["hidden_acceptance_min"] == pytest.approx(r["hidden_acceptance_max"], abs=2e-12)
    assert r["null_acceptance"] <= r["support_fraction"] + 2e-12
    assert r["hidden_acceptance_min"] >= 3 / 32


def test_projector_domination_low_tail_for_arbitrary_supported_pure_states():
    # Two almost-parallel lines give an arbitrarily small positive eigenvalue.
    # The claim controls the input's weight there, not a uniform spectral gap.
    for angle in (1e-3, 0.05, 0.3, 0.9):
        v = np.array([np.cos(angle), np.sin(angle)])
        p = np.diag([1.0, 0.0])
        q = np.outer(v, v)
        values, vectors = np.linalg.eigh(p + q)
        for threshold in (0.001, 0.01, 0.1, 0.25, 0.5):
            basis = vectors[:, values < threshold]
            low = basis @ basis.T
            assert np.linalg.norm(low @ p, 2) ** 2 <= threshold + 1e-14
            assert np.linalg.norm(low @ q, 2) ** 2 <= threshold + 1e-14


@pytest.mark.parametrize("m", [1, 2, 3, 10, 20, 50])
@pytest.mark.parametrize("error", [0.1, 1e-6, 1e-320])
def test_batch_schedule_error_and_sqrt_index_cost(m, error):
    r = batch_parameters(m, error)
    assert r["false_negative_upper_bound"] <= error
    assert r["false_positive_upper_bound"] <= error
    assert 2 ** r["copies_per_block"] >= 2 * r["subgroup_order"]
    assert r["random_schedule_length"] ** 2 >= 4 * r["candidate_batches"]
    assert r["candidate_batches"] * r["subgroup_order"] == r["candidate_count"]


def test_invalid_inputs_and_allocation_guards():
    for rows, rhs, width in [((2,), (0,), 1), ((0,), (2,), 1), ((0,), (), 1), ((), (), -1)]:
        with pytest.raises(ValueError):
            affine_solution(rows, rhs, width)
    with pytest.raises(ValueError, match="guard"):
        fiber_state((), (), 100)
    with pytest.raises(ValueError, match="guard"):
        binary_image_reference(3, 3, 0)
    with pytest.raises(ValueError, match="guard"):
        batch_reference(3, 3)
    with pytest.raises(ValueError):
        binary_image_reference(1, 1, 2)
    with pytest.raises(ValueError):
        swap_coset((1, 1))
