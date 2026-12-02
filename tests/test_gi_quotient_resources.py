"""Exact converter precision and the subfactorial recurrence's arithmetic."""

from fractions import Fraction
from math import comb, factorial, log
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_quotient_resources import converter_parameters, recurrence_report, split_schedule  # noqa: E402


@pytest.mark.parametrize("b", [1, 2, 3, 10, 50, 100])
@pytest.mark.parametrize("error", [Fraction(1, 10), Fraction(1, 10000), 1e-320])
def test_converter_parameters_preserve_large_integers_and_tiny_errors(b, error):
    r = converter_parameters(b, error)
    delta = Fraction(str(error)) if isinstance(error, float) else error
    assert r["group_order"] == factorial(b)
    assert Fraction(r["ideal_squared_error_bound"]) <= delta ** 2 / 4
    assert Fraction(r["synthesis_operator_error_budget"]) == delta / 2
    j, m = r["grover_iterations"], r["effective_group_order"]
    assert (j - 1) ** 2 < m <= j ** 2
    assert r["nonempty_subsets"] == 2 ** r["input_copies"] - 1


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16, 50, 100, 1000, 10000])
def test_integer_schedule_telescope_and_core_envelope(m):
    r = recurrence_report(m)
    schedule = split_schedule(m)
    assert sum(b for _, _, b in schedule) + r["leaf"] == m
    assert r["levels"] == len(schedule)
    for n, a, b in schedule:
        assert a + b == n and 0 < b <= a
        assert b == n // (n - 1).bit_length()
        assert log(factorial(b)) <= n
    assert r["log_stripped_gate_recurrence"] <= r["log_stripped_gate_upper_envelope"] + 1e-8
    if m <= 2000:
        product = 1
        for n, _, b in schedule:
            product *= comb(n, b)
        assert product == r["exact_outer_index_product"] == r["exact_telescoped_index"]


def test_guards():
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            split_schedule(bad)
        with pytest.raises(ValueError):
            converter_parameters(bad)
    for bad in (0, -1, Fraction(1, 2), float("nan"), True):
        with pytest.raises(ValueError):
            converter_parameters(3, bad)
    with pytest.raises(ValueError, match="guard"):
        split_schedule(1_000_001)
