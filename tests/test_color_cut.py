"""The virtual induction cut carries a genuine right permutation action."""

from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from color_cut import check_cut  # noqa: E402


@pytest.mark.parametrize("base", [(2,), (1, 1), (2, 1)])
def test_all_three_color_orientations_and_both_cuts(base):
    for signs in product((-1, 1), repeat=3):
        runs = tuple(zip((2, 2, 2), signs))
        sizes = []
        for p in (1, 2):
            n, factorization, intertwining = check_cut(base, runs, p)
            assert n > 0 and max(factorization, intertwining) < 2e-13
            sizes.append(n)
        assert sizes[0] == sizes[1]


def test_repeated_pending_negative_colors_carry_a_phase():
    args = ((2, 1), ((2, 1), (2, 1), (2, -1)), 2)
    assert check_cut(*args)[2] < 1e-13
    assert check_cut(*args, omit_sign=True)[2] > 2
