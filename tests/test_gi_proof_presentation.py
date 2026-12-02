"""Bounded reference checks for the converter's proof-presentation details.

The subset probabilities use exact rational arithmetic. The small dense
projector checks include unused encoding states, but are neither a proof for
all degrees nor a polynomial-cost or finite-gate circuit compiler.
"""

from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_nonabelian_quotient import anchor_scalar_basis  # noqa: E402
from gi_product_batch_probe import pair_involution  # noqa: E402


def _nonempty_subset_probabilities(copies):
    """Enumerate only the bounded reference distribution, not the circuit."""
    if copies < 1:
        raise ValueError("a nonempty subset requires at least one copy")
    law = {0: Fraction(1)}
    for remaining in range(copies, 0, -1):
        next_law = {}
        for prefix, mass in law.items():
            one = (Fraction(1, 2) if prefix else
                   Fraction(2 ** (remaining - 1), 2 ** remaining - 1))
            next_law[2 * prefix] = mass * (1 - one)
            next_law[2 * prefix + 1] = mass * one
        law = next_law
    return law


def _rank_one_flag_test(vector):
    """Dense prepare--source-test--unprepare reference with data-first axes."""
    dimension = len(vector)
    source = np.zeros(dimension)
    source[0] = 1
    difference = source - vector
    # A Householder preparer is convenient only for this small dense check.
    if np.linalg.norm(difference) < 1e-14:
        prepare = np.eye(dimension)
    else:
        difference /= np.linalg.norm(difference)
        prepare = np.eye(dimension) - 2 * np.outer(difference, difference)
    np.testing.assert_allclose(prepare @ source, vector, atol=2e-14)
    flip = np.array([[0., 1.], [1., 0.]])
    source_test = (np.eye(2 * dimension)
                   + np.kron(np.outer(source, source), flip - np.eye(2)))
    return np.kron(prepare, np.eye(2)) @ source_test @ np.kron(prepare.T, np.eye(2))


@pytest.mark.parametrize("copies", range(1, 11))
def test_sequential_nonempty_subset_distribution_is_exactly_uniform(copies):
    law = _nonempty_subset_probabilities(copies)
    count = 2 ** copies - 1
    assert set(law) == set(range(count + 1))
    assert law[0] == 0
    assert all(law[subset] == Fraction(1, count) for subset in range(1, count + 1))
    assert sum(law.values()) == 1


def test_empty_subset_register_is_not_a_zero_copy_converter():
    with pytest.raises(ValueError, match="at least one copy"):
        _nonempty_subset_probabilities(0)


@pytest.mark.parametrize("m", [2, 3])
def test_shared_flag_anchor_projector_preserves_coherence_and_rejects_padding(m):
    group = tuple(permutations(range(1, m + 1)))
    order = len(group)
    valid_dimension = order ** 2
    # Always leave a nonempty invalid sector, including when m=2 gives 4
    # valid pair states. Its exact encoding is immaterial to this reference.
    dimension = 1 << valid_dimension.bit_length()
    signs = np.array([(-1) ** sum(p[i] > p[j] for i in range(m)
                                 for j in range(i + 1, m)) for p in group])
    uniform = np.zeros(dimension)
    signed = np.zeros(dimension)
    uniform[:valid_dimension] = 1 / order
    signed[:valid_dimension] = np.kron(signs, signs) / order
    np.testing.assert_allclose(np.dot(uniform, signed), 0, atol=2e-14)

    projector = np.outer(uniform, uniform) + np.outer(signed, signed)
    reference_basis = np.zeros((dimension, 2))
    reference_basis[:valid_dimension] = anchor_scalar_basis(m)[:, :2]
    np.testing.assert_allclose(projector, reference_basis @ reference_basis.T, atol=2e-14)
    np.testing.assert_allclose(projector @ projector, projector, atol=2e-14)

    first = _rank_one_flag_test(uniform)
    second = _rank_one_flag_test(signed)
    shared_flag = second @ first
    flip = np.array([[0., 1.], [1., 0.]])
    expected = np.eye(2 * dimension) + np.kron(projector, flip - np.eye(2))
    np.testing.assert_allclose(shared_flag, expected, atol=3e-13)
    np.testing.assert_allclose(first @ second, shared_flag, atol=3e-13)
    np.testing.assert_allclose(shared_flag.T @ shared_flag, np.eye(2 * dimension), atol=3e-13)

    blocks = shared_flag.reshape(dimension, 2, dimension, 2)
    np.testing.assert_allclose(blocks[:, 1, :, 0], projector, atol=3e-13)
    np.testing.assert_allclose(blocks[:, 0, :, 0], np.eye(dimension) - projector, atol=3e-13)
    coherent = (uniform + 1j * signed) / np.sqrt(2)
    np.testing.assert_allclose(shared_flag @ np.kron(coherent, [1., 0.]),
                               np.kron(coherent, [0., 1.]), atol=3e-13)
    invalid = np.eye(dimension)[:, valid_dimension:]
    np.testing.assert_allclose(blocks[:, 1, :, 0] @ invalid, 0, atol=3e-13)
    np.testing.assert_allclose(blocks[:, 0, :, 0] @ invalid, invalid, atol=3e-13)

    # Check the independently constructed hidden pair actions, not just the
    # scalar-basis formula. Padding is outside the physical group subspace.
    for hidden in group:
        action = np.eye(dimension)
        action[:valid_dimension, :valid_dimension] = pair_involution(m, hidden)
        np.testing.assert_allclose(action @ projector, projector, atol=2e-14)
        np.testing.assert_allclose(projector @ action, projector, atol=2e-14)


def test_trivial_factor_has_one_anchor_vector_and_a_one_copy_bypass():
    np.testing.assert_array_equal(anchor_scalar_basis(1), np.ones((1, 1)))
    np.testing.assert_array_equal(pair_involution(1, (1,)), np.ones((1, 1)))
    assert _nonempty_subset_probabilities(1) == {0: Fraction(0), 1: Fraction(1)}

    # For S_1 the uniform and sign vectors coincide: toggling twice would
    # erase acceptance, so the b>=2 two-orthogonal-vector construction must
    # not be applied. The one-copy bypass needs no such test.
    single_test = _rank_one_flag_test(np.array([1., 0.]))
    np.testing.assert_allclose(single_test @ single_test, np.eye(4), atol=2e-14)
    assert not np.allclose(single_test, np.eye(4))
