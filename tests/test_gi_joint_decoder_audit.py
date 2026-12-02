"""Syndrome composition and the state-conversion sample lower bound."""

from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_joint_decoder_audit import (  # noqa: E402
    quotient_mixture_reference, quotient_sample_bound, syndrome_composition_reference,
    syndrome_statistics, support_syndrome_reference,
)


@pytest.mark.parametrize("n,t", [(1, 1), (2, 3), (12, 4), (factorial(50), 300)])
def test_exact_syndrome_distribution(n, t):
    record = syndrome_statistics(n, t)
    q = 2 ** t
    p, r = Fraction(record["hidden_zero_probability"]), Fraction(record["hidden_each_nonzero_probability"])
    assert p + (q - 1) * r == 1
    assert p - Fraction(1, q) == Fraction(record["total_variation"])
    assert Fraction(record["classical_sample_scale"]) == n + Fraction(n * n, q)


@pytest.mark.parametrize("a,b,la,lb", [
    (2, 2, (0,), (0,)), (2, 2, (0, 0), (0, 0)),
    (3, 2, (0,), (0,)), (3, 2, (0, 0), (0, 0)), (3, 3, (0,), (0,)),
])
def test_all_syndromes_compose_to_original_normalized_global_frame(a, b, la, lb):
    result = syndrome_composition_reference(a, b, la, lb)
    for key, value in result.items():
        if key.endswith("error"):
            assert value < 2e-12


@pytest.mark.parametrize("a,b,t", [(1, 2, 1), (1, 2, 2), (1, 2, 3), (2, 2, 1), (1, 3, 1)])
def test_same_unknown_factor_mixture_purity_and_full_syndrome_law(a, b, t):
    record = quotient_mixture_reference(a, b, t)
    for key in ("chi_squared_error", "mixture_trace_error", "syndrome_law_error", "null_syndrome_error"):
        assert record[key] < 2e-12
    assert record["trace_distance"] <= record["trace_distance_bound"] + 2e-12


@pytest.mark.parametrize("n", [1, 2, 6, 24, factorial(50), 2 ** 400])
@pytest.mark.parametrize("delta", [Fraction(0), Fraction(1, 32), Fraction(1, 8)])
def test_sample_threshold_is_exact_at_large_orders(n, delta):
    record = quotient_sample_bound(n, delta)
    t = record["minimum_input_copies_lower_bound"]
    threshold = 1 + n * (1 - 4 * delta) ** 2
    assert Fraction(record["required_two_to_input_copies"]) == threshold
    assert 2 ** (t - 1) < threshold <= 2 ** t


@pytest.mark.parametrize("error", [-1, Fraction(1, 4), 0.4, float("nan"), float("inf"), True])
def test_invalid_conversion_error(error):
    with pytest.raises(ValueError):
        quotient_sample_bound(2, error)


def test_parameter_and_resource_guards():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            syndrome_statistics(bad, 2)
        with pytest.raises(ValueError):
            quotient_sample_bound(bad)
    with pytest.raises(ValueError, match="guard"):
        quotient_mixture_reference(3, 3, 3)
    with pytest.raises(ValueError, match="guard"):
        syndrome_composition_reference(3, 3, (0, 0), (0, 0))
    with pytest.raises(ValueError, match="guard"):
        syndrome_composition_reference(2, 2, (0,) * 5, (0,) * 5)
    with pytest.raises(ValueError):
        syndrome_composition_reference(2, 2, (), ())


def test_sharp_syndromes_do_not_have_a_common_membership_basis():
    record = support_syndrome_reference()
    assert record["each_support_rank"] == 39
    assert record["sum_spectrum_error"] < 2e-12
    assert record["commutator_operator_norm"] == pytest.approx(2 * 2 ** 0.5 / 9)
    assert record["sum_min_eigenvalue"] == pytest.approx(8 / 3)
    assert record["sum_max_eigenvalue"] == pytest.approx(8)
