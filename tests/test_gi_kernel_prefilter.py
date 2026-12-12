"""Finite tests of the parity-subgroup prefilter (not a quantum compiler)."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import factorial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_kernel_prefilter import dense_reference, parameters  # noqa: E402


@pytest.mark.parametrize("b,t", [(2, 2), (3, 3), (4, 4)])
def test_rank_fraction_kernel_size_and_missing_formal_mass(b, t):
    p = parameters(b, t)
    order = 2**p["rank"]
    total, good, misses, expected_hits = order**t, 0, 0, 0
    for labels in product(range(order), repeat=t):
        subset_sums = [0]
        for chi in labels:
            subset_sums.extend([old ^ chi for old in subset_sums])
        hits = subset_sums.count(0) - 1
        full = len(set(subset_sums)) == order
        if full:
            assert hits == p["kernel_count"]
            good += 1
        else:
            misses += hits
        expected_hits += hits
    assert Fraction(good, total) == p["full_rank_fraction"]
    assert Fraction(expected_hits, total) == Fraction(p["subset_count"], order)
    formal_bad = Fraction(misses, expected_hits)
    assert formal_bad == 1 - Fraction(order*p["kernel_count"], p["subset_count"])*p["full_rank_fraction"]
    assert formal_bad <= 1-p["full_rank_fraction"] + Fraction(order-1,p["subset_count"])


@lru_cache(maxsize=1)
def _dense():
    return dense_reference(3, 2)


def test_nonnormal_s3_projector_order_and_success_stack():
    r = _dense()
    assert r["dimension"] == 324
    assert r["full_rank_fraction"] == pytest.approx(3/4)
    assert r["compatibility_counts_ok"]
    assert r["stack_identity_error"] < 1e-12
    assert r["compressed_gram_error"] < 1e-12
    assert r["frame_good_commutator"] > 2
    assert r["formal_mean_norm2"] == pytest.approx(1)
    assert r["formal_bad_mass"] == pytest.approx(1/2)
    assert r["frame_variance"] == pytest.approx(17/3)


def test_nonnormal_s3_grover_action_on_the_mixed_source():
    r = _dense()
    assert r["isometry_error"] < 1e-12
    assert r["bad_error2"] == pytest.approx(1-r["full_rank_fraction"]+r["formal_bad_mass"])
    assert r["error2"] == pytest.approx(r["bad_error2"] + r["good_error2"])
    assert r["good_error2"] <= 3 * r["good_variance"] + 1e-12
    assert r["good_variance"] <= r["frame_variance"] + 1e-12
    assert 0 < r["success"] < 1


@pytest.mark.parametrize("b", [3, 4, 5, 10, 51, 100])
def test_effective_mass_and_accuracy_at_large_t(b):
    size = factorial(b)
    t = 2*size.bit_length()+24
    p = parameters(b, t)
    order = 1 << p["rank"]
    assert 1 <= p["effective_mass"] < Fraction(size**2, 2*order)
    assert p["effective_mass"] > Fraction(size**2, 4*order)
    p_bad = 1-p["full_rank_fraction"]
    formal_bad = 1-Fraction(order*p["kernel_count"],p["subset_count"])*p["full_rank_fraction"]
    assert 3*Fraction(p["mass"]-1,p["subset_count"]) + p_bad + formal_bad < Fraction(1,2**20)


@pytest.mark.parametrize("args", [(1, 3), (2, 1), (4, 3), (True, 4), (3, 0)])
def test_parameter_guards(args):
    with pytest.raises(ValueError):
        parameters(*args)


@pytest.mark.parametrize("args", [(4, 4), (3, 3), (3, 1000), (2, 4)])
def test_dense_guard_before_allocation(args):
    with pytest.raises(ValueError):
        dense_reference(*args)
