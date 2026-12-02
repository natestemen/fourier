"""Point-stabilizer coordinates, guessed untwisting, and weak-state limits."""

from fractions import Fraction
from itertools import permutations
from math import factorial
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_decision_search import (  # noqa: E402
    ideal_point_search, known_guess_reference, point_restriction_reference,
    point_search_reference, weak_chi_squared, weak_copy_bound, weak_marginal_reference,
)


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_exhaustive_point_stabilizer_search(m):
    result = point_search_reference(m)
    assert result["hidden_permutations"] == factorial(m)
    assert result["reconstruction_failures"] == result["nonunique_hidden_stages"] == 0
    assert result["total_ideal_membership_tests"] == factorial(m) * (m * (m + 1) // 2 - 1)
    assert result["null_recovered"] is None
    assert result["null_membership_tests"] == m
    for hidden in permutations(range(1, m + 1)):
        trace = ideal_point_search(m, hidden)
        assert trace["recovered"] == hidden
        assert len(trace["stages"][0]["accepted_images"]) == 1
        assert trace["stages"][0]["accepted_images"][0] == hidden[-1]


def test_trivial_search_and_state_restriction():
    assert ideal_point_search(1, (1,))["recovered"] == (1,)
    assert ideal_point_search(1, None)["recovered"] is None
    record = point_restriction_reference()
    assert record["inside_cases"] == 6 and record["outside_cases"] == 12
    for key, value in record.items():
        if key.endswith("error"):
            assert value < 2e-12


@pytest.mark.parametrize("a,b", [(2, 2), (1, 3)])
def test_correct_guess_preserves_a_and_wrong_guess_erases_coherence(a, b):
    record = known_guess_reference(a, b)
    assert record["correct_cases"] == factorial(a) * factorial(b)
    assert record["wrong_cases"] == factorial(a) * factorial(b) * (factorial(b) - 1)
    for key in ("correct_guess_error", "wrong_guess_null_error", "null_input_error"):
        assert record[key] < 2e-12


@pytest.mark.parametrize("a,b,t", [(2, 2, 1), (2, 2, 2), (2, 2, 3), (1, 3, 2)])
def test_actual_active_marginal_and_weak_copy_chi_squared(a, b, t):
    record = weak_marginal_reference(a, b, t)
    assert Fraction(record["visibility"]) == Fraction(1, factorial(b))
    assert Fraction(record["chi_squared_exact"]) == (1 + Fraction(1, factorial(b) ** 2)) ** t - 1
    assert record["active_marginal_error"] < 2e-12
    assert record["chi_squared_error"] < 2e-12
    assert record["trace_distance"] <= record["trace_distance_bound"] + 2e-12


@pytest.mark.parametrize("n", [1, 2, 6, factorial(50), 2 ** 500])
@pytest.mark.parametrize("delta", [Fraction(0), Fraction(1, 32), Fraction(1, 8)])
def test_large_exact_weak_state_necessary_threshold(n, delta):
    record = weak_copy_bound(n, delta)
    a = (1 - 4 * delta) ** 2
    assert Fraction(record["necessary_power_base"]) == 1 + Fraction(1, n * n)
    assert Fraction(record["necessary_power_threshold"]) == 1 + a
    coarse = Fraction(record["rational_copy_lower_bound"])
    assert coarse == 2 * n * n * a / (2 + a)
    integer = record["integer_copy_lower_bound"]
    assert integer - 1 < coarse <= integer
    if n <= 6:
        # The conservative integer lower bound cannot exceed the exact
        # minimum satisfying the necessary power inequality.
        exact_t = 1
        while weak_chi_squared(n, exact_t) < a:
            exact_t += 1
        assert integer <= exact_t


def test_zero_error_quadratic_lower_bound_is_exact_rational_arithmetic():
    for n in (2, 6, factorial(100)):
        assert Fraction(weak_copy_bound(n)["rational_copy_lower_bound"]) == Fraction(2 * n * n, 3)


def test_parameter_and_resource_guards():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            ideal_point_search(bad, None)
        with pytest.raises(ValueError):
            weak_copy_bound(bad)
        with pytest.raises(ValueError):
            weak_chi_squared(2, bad)
    for error in (-1, Fraction(1, 4), float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            weak_copy_bound(2, error)
    with pytest.raises(ValueError):
        ideal_point_search(3, (1, 1, 3))
    with pytest.raises(ValueError, match="guard"):
        point_search_reference(8)
    with pytest.raises(ValueError, match="guard"):
        known_guess_reference(3, 3)
    with pytest.raises(ValueError, match="guard"):
        weak_marginal_reference(3, 3, 3)
    with pytest.raises(ValueError, match="guard"):
        weak_chi_squared(2 ** 1000, 10000)
    with pytest.raises(ValueError, match="guard"):
        point_search_reference(100_000_000)
    with pytest.raises(ValueError, match="guard"):
        known_guess_reference(100_000_000, 2)
    with pytest.raises(ValueError, match="guard"):
        weak_marginal_reference(1, 1, 100_000_000)
