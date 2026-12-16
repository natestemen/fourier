"""All-sector lifting checked in Fourier coordinates, including mixed signs."""
from itertools import combinations
from math import isqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from strip_lift import lift_check, seed  # noqa: E402
from streaming_induction import partitions, tableaux, shape_of_word, tableau_contents  # noqa: E402


def test_seed_is_legal_and_has_the_prescribed_young_eigenvalues():
    for b in range(1, 20):
        for shape in partitions(b):
            runs, word = seed(tuple(shape))
            assert len(runs) <= 2*isqrt(b)
            assert shape_of_word(word) == tuple(shape)
            contents = tableau_contents(word)
            start = 0
            for k, sign in runs:
                for i in range(start+1, start+k):
                    assert contents[i] - contents[i-1] == sign
                start += k
            assert start == b


def check_block(shape, subset, p, nu):
    initial, expected, restored, j = lift_check(shape, subset, p, nu)
    np.testing.assert_allclose(initial, expected[:, :, j], atol=2e-14, rtol=0)
    np.testing.assert_allclose(restored, expected, atol=2e-14, rtol=0)
    flat = restored.reshape(len(restored), -1)
    np.testing.assert_allclose(flat.T.conj() @ flat, np.eye(flat.shape[1]), atol=2e-14)


@pytest.mark.parametrize("b", (2, 3, 4))
def test_every_subset_and_all_irreps_through_s6(b):
    for m in range(7-b):
        for part in partitions(m):
            shape = tuple(part)
            for subset in combinations(range(1, m+b+1), b):
                for word in tableaux(shape):
                    for nu in partitions(b):
                        check_block(shape, subset, word, tuple(nu))


def test_five_insertions_with_nontrivial_row_and_column_runs():
    for nu in partitions(5):
        check_block((1,), (1, 2, 3, 5, 6), (1,), tuple(nu))
