"""Collective, common-basis-invariant detector checks, not a general no-go."""

from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_joint_spectrum import (  # noqa: E402
    binary_chi2, block_distances, s3_sector_scramble, scrambled_chi2, signed_swap_gap,
)


@pytest.mark.parametrize("n,d,t", [(2,2,1), (2,2,3), (3,3,2), (4,2,2), (4,4,1)])
def test_conditional_densities_against_scrambled_moment(n, d, t):
    chi, dist = block_distances(n, d, t)
    assert chi == pytest.approx(scrambled_chi2(n, d, t), abs=2e-12)
    assert 0 < dist <= (chi**0.5 / 2) + 2e-12


@pytest.mark.parametrize("n,d", [(2,2), (3,3), (4,2), (4,4), (6,3), (6,6)])
def test_universal_nontrivial_single_copy_second_moment(n, d):
    assert scrambled_chi2(n, d, 1) == pytest.approx(1/(n-1))


@pytest.mark.parametrize("n,t", [(2,1), (2,3), (4,4), (6,4)])
def test_hypergeometric_signs_against_raw_permutations(n, t):
    assert float(binary_chi2(n, t)) == pytest.approx(scrambled_chi2(n, 2, t))


def test_known_finite_distance_binary_and_identity_exception():
    # For one copy, equal labels are perfectly phased. For unequal labels
    # the residual off diagonal equals -1/(N-1). The total distance is 1/N.
    assert block_distances(4,2,1)[1] == pytest.approx(1/4)
    chi, distance = block_distances(2,1,2)
    assert chi == pytest.approx(3)
    assert distance == pytest.approx(0.75)


def test_large_exact_binary_moment():
    # Do not compare floats of two exponentially small differences.
    assert binary_chi2(1000, 1) == Fraction(1, 999)
    chi = binary_chi2(720, 3)
    assert 0 < chi <= Fraction(4*3*64, 720-64*3)


@pytest.mark.parametrize("order,centralizer,copies", [(2,2,1), (2,2,2), (3,3,1), (3,3,2)])
def test_s3_sector_preserving_scramble(order, centralizer, copies):
    chi, gap, mean_q, moment = s3_sector_scramble(order, copies)
    assert mean_q == pytest.approx(centralizer/6)
    assert chi == pytest.approx(moment, abs=2e-12)
    assert 0 < gap <= chi**0.5/2 + 1e-12


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_achievable_signed_swap_gap_all_label_permutations(n):
    for p in permutations(range(n)):
        assert signed_swap_gap(p) == Fraction(1, 2*n)


def test_guards():
    for args in [(6,4,1), (8,2,2), (4,2,0), (True,1,1)]:
        with pytest.raises(ValueError):
            scrambled_chi2(*args)
    with pytest.raises(ValueError):
        block_distances(6,2,3)
    with pytest.raises(ValueError):
        signed_swap_gap([1,1])
    with pytest.raises(ValueError):
        binary_chi2(3, 2)
