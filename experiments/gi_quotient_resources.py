"""Exact parameters and unbalanced recurrence for the subset quotient converter.

No full decoder or finite-gate compiler is implemented here. The gate bound
proved in gi-pgm-note.md is exp(0.5*m*ln ln m+O(m)) at constant error for
the supplied-state, order-two S_m-wreath decision family, NOT general HSP.
Resource tables isolate the combinatorial recurrence from polynomial gate,
precision, and sample overheads. They are not finite-size gate estimates.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from math import comb, exp, factorial, isqrt, lgamma, log


def _integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def converter_parameters(b: int, error=Fraction(1, 100)) -> dict:
    _integer(b, "b")
    if isinstance(error, bool):
        raise ValueError("error must lie strictly between zero and one half")
    try:
        delta = Fraction(str(error)) if isinstance(error, float) else Fraction(error)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid error") from exc
    if not 0 < delta < Fraction(1, 2):
        raise ValueError("error must lie strictly between zero and one half")
    order = factorial(b)
    abelianization = 1 if b == 1 else 2
    effective_order = order * order // abelianization
    threshold = 1 + 12 * (effective_order - 1) / delta ** 2
    ceiling = (threshold.numerator + threshold.denominator - 1) // threshold.denominator
    copies = max(1, (ceiling - 1).bit_length())
    subsets = 2 ** copies - 1
    iterations = isqrt(effective_order)
    if iterations * iterations < effective_order:
        iterations += 1
    return {
        "b": b, "group_order": order, "effective_group_order": effective_order,
        "requested_trace_error": str(delta), "input_copies": copies,
        "nonempty_subsets": subsets, "grover_iterations": iterations,
        "stack_or_inverse_calls": 2 * iterations + 1,
        "ideal_squared_error_bound": str(Fraction(3 * (effective_order - 1), subsets)),
        "synthesis_operator_error_budget": str(delta / 2),
        "dilution_amplitude_formula": "sqrt(M)*sin(pi/(4*j+2)), j=ceil(sqrt(M))",
        "scope": "Counts primitive stack calls, not elementary gates. A stack and selected fusion have polynomial coherent cost.",
    }


def split_schedule(m: int) -> tuple[tuple[int, int, int], ...]:
    """Use an integer-defined split: b=floor(n/ceil(log2(n))), a=n-b."""
    _integer(m, "m")
    if m > 1_000_000:
        raise ValueError("schedule exceeds degree guard")
    levels, n = [], m
    while n > 2:
        width = (n - 1).bit_length()
        b = max(1, n // width)
        levels.append((n, n - b, b))
        n -= b
    return tuple(levels)


def recurrence_report(m: int, *, exact_index_limit=2000) -> dict:
    _integer(exact_index_limit, "exact_index_limit")
    schedule = split_schedule(m)
    leaf = schedule[-1][1] if schedule else m
    log_indices = [lgamma(n + 1) - lgamma(a + 1) - lgamma(b + 1) for n, a, b in schedule]
    log_outer = sum(log_indices) / 2
    max_converter = max((lgamma(b + 1) for _, _, b in schedule), default=0.0)
    # Unroll the stripped recurrence C(n)=sqrt(binomial(n,b))*(C(a)+b!).
    # Sample/precision/elementary-gate overheads are intentionally NOT folded in.
    log_core = 0.0
    for (n, a, b), log_index in reversed(tuple(zip(schedule, log_indices))):
        converter = lgamma(b + 1)
        hi, lo = max(log_core, converter), min(log_core, converter)
        log_core = log_index / 2 + hi + log(1 + exp(lo - hi))
    record = {
        "m": m, "levels": len(schedule), "leaf": leaf,
        "splits": [{"n": n, "a": a, "b": b} for n, a, b in schedule],
        "log_outer_index_sqrt": log_outer,
        "max_log_converter_factorial": max_converter,
        "log_stripped_gate_recurrence": log_core,
        "log_stripped_gate_upper_envelope": log_outer + max_converter + log(len(schedule) + 1),
        "asymptotic_leading_term": 0.5 * m * log(log(m)) if m >= 3 else 0.0,
        "log_previous_primitive_scale": 0.5 * lgamma(m + 1) - 0.5 * (m // 2) * log(2),
        "scope": "Natural logarithms; stripped combinatorial recurrence only, not a full finite-size gate or qubit count.",
    }
    if m <= exact_index_limit:
        product = 1
        denominator = factorial(leaf)
        for n, a, b in schedule:
            product *= comb(n, b)
            denominator *= factorial(b)
        telescoped = factorial(m) // denominator
        if product != telescoped or factorial(m) % denominator:
            raise ArithmeticError("exact telescoping identity failed")
        record["exact_outer_index_product"] = product
        record["exact_telescoped_index"] = telescoped
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(recurrence_report(args.m), indent=2, allow_nan=False))
