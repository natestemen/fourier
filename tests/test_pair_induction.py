"""Two-insertion checks against ordinary induction and direct Young matrices."""

from itertools import combinations, permutations
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pair_induction import (  # noqa: E402
    extensions, insertion_digits, pair_bases, pair_direct, pair_fused, pair_sectors,
    pair_sequential, skew_vector, sweep_indices,
)
from streaming_induction import (  # noqa: E402
    partitions, tableaux, young_generator, young_transversal,
)


@pytest.mark.parametrize("m", range(7))
def test_pair_signed_blocks_and_independent_compositions(m):
    for part in partitions(m):
        shape = tuple(part)
        expected = pair_sequential(shape)
        direct = pair_direct(shape)
        fused = pair_fused(shape)
        np.testing.assert_allclose(direct, expected, atol=2e-14, rtol=0)
        np.testing.assert_allclose(fused, expected, atol=2e-14, rtol=0)
        np.testing.assert_allclose(fused.T @ fused, np.eye(len(fused)), atol=2e-14, rtol=0)


@pytest.mark.parametrize("shape", [(), (2,), (1, 1), (2, 1), (3, 2), (3, 2, 1)])
def test_intertwining_and_scalar_signs_including_skew_mixing(shape):
    n = sum(shape)+2
    half = comb(n, 2)*len(tableaux(shape))
    inputs, outputs = pair_bases(shape)
    src = {key: i for i, key in enumerate(inputs)}
    swap = [src[b, a, p] for a, b, p in inputs]
    # Independently restrict Young's full generator to the right skew paths.
    pos = {key: i for i, key in enumerate(outputs)}
    right = np.zeros((2*half, 2*half))
    prefix = tableaux(shape)[0]
    for mu, paths in extensions(shape):
        indices = [tableaux(mu).index(prefix+path) for path in paths]
        generator = young_generator(mu, n-1)[np.ix_(indices, indices)]
        for q in tableaux(mu):
            idx = [pos[mu, q, path] for path in paths]
            right[np.ix_(idx, idx)] = generator
    direct = pair_direct(shape)
    np.testing.assert_allclose(right @ direct, direct[:, swap], atol=2e-14, rtol=0)
    plus, minus = pair_sectors(shape)
    for sector in (plus, minus):
        assert sector.matrix.shape == (half, half)
        np.testing.assert_allclose(sector.source[swap], sector.sign*sector.source, atol=1e-14)
        np.testing.assert_allclose(right @ sector.target, sector.sign*sector.target, atol=1e-14)
        np.testing.assert_allclose(direct @ sector.source, sector.target @ sector.matrix,
                                   atol=2e-14, rtol=0)
        np.testing.assert_allclose(sector.matrix.T @ sector.matrix, np.eye(half), atol=2e-14)
    np.testing.assert_allclose(plus.target.T @ direct @ minus.source, 0, atol=1e-14)


def test_singleton_strips_have_opposite_sign_and_disconnected_is_not_hadamard():
    paths = dict(extensions((1,)))
    assert skew_vector((1,), paths[(3,)], -1) is None
    assert skew_vector((1,), paths[(1, 1, 1)], 1) is None
    disconnected = paths[(2, 1)]
    np.testing.assert_allclose(skew_vector((1,), disconnected, 1), [0.5, np.sqrt(3)/2])
    np.testing.assert_allclose(skew_vector((1,), disconnected, -1), [np.sqrt(3)/2, -0.5])


def test_ordered_image_digits_and_sweep_as_literal_permutations():
    for n in range(2, 19):
        for a, b in permutations(range(1, n+1), 2):
            i, j = insertion_digits(n, a, b)
            word = list(range(1, n+1))
            for first, stop in ((j, n), (i, n-1)):
                word.insert(stop-1, word.pop(first-1))
            assert word[-2:] == [a, b]
            assert word[:-2] == sorted(word[:-2])
        for a, b in combinations(range(1, n+1), 2):
            word = list(range(1, n+1))
            for k in reversed(sweep_indices(n, a, b)):
                word[k-1], word[k] = word[k], word[k-1]
            assert word[-2:] == [a, b]
            assert word[:-2] == sorted(word[:-2])


def test_sweep_agrees_with_young_action_and_is_sensitive_to_order():
    shape = (3, 2, 1)
    n = sum(shape)
    basis = tableaux(shape)
    worst_reversed = 0
    for a, b in combinations(range(1, n+1), 2):
        expected = young_transversal(shape, n, b) @ young_transversal(shape, n-1, a)
        action = np.eye(len(basis))
        for k in sweep_indices(n, a, b):
            action = young_generator(shape, k) @ action
        np.testing.assert_allclose(action, expected, atol=1e-14)
        worst_reversed = max(worst_reversed, np.linalg.norm(action.T-expected))
    assert worst_reversed > 1


def test_duplicate_images_and_reversed_representative_rejected():
    with pytest.raises(ValueError, match="distinct"):
        insertion_digits(4, 2, 2)
    with pytest.raises(ValueError, match="increasing"):
        sweep_indices(4, 3, 2)
