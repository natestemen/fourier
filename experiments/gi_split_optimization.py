"""Optimize only the factorial-converter recursion, not a quantum algorithm.

The integer split improves the proved exponent to
    0.5*m*(ln ln m - ln ln ln m) + O(m).
This exponent is also optimal up to O(m) WITHIN the stripped recurrence
that charges sqrt(binomial(n,b)) lifting and b! conversion. It is not a
lower bound on general quantum algorithms or on improved converters.

Schedules and telescoping products use exact integers. Dynamic programming
uses floating-point natural logarithms; its finite-size values exclude
polynomial gates, precision, sample overheads, and implementation constants.
They are not elementary gate counts or a numerical proof of the asymptotics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import comb, exp, factorial, lgamma, log, log1p

from gi_quotient_resources import split_schedule as previous_schedule


MAX_DEGREE = 1_000_000
MAX_DP_DEGREE = 4096
MAX_EXACT_DEGREE = 2000


def _degree(value: int, *, maximum: int = MAX_DEGREE) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("degree must be a positive integer")
    if value > maximum:
        raise ValueError("degree exceeds computation guard")


def optimized_split(n: int) -> int:
    """Exact integer schedule; the asymptotically improved rule starts at 64."""
    _degree(n)
    if n <= 2:
        raise ValueError("base degrees have no split")
    k = (n - 1).bit_length()  # ceil(log2(n))
    if n < 64:
        return n // k
    h = k.bit_length() - 1  # floor(log2(k))
    return max(1, n * h // (8 * k))


def optimized_schedule(m: int) -> tuple[tuple[int, int, int], ...]:
    _degree(m)
    levels, n = [], m
    while n > 2:
        b = optimized_split(n)
        levels.append((n, n - b, b))
        n -= b
    return tuple(levels)


def _validated_path(m: int, levels) -> tuple[tuple[tuple[int, int, int], ...], int]:
    _degree(m)
    path, n = tuple(levels), m
    for level in path:
        if not isinstance(level, (tuple, list)) or len(level) != 3:
            raise ValueError("each path level must contain (n, a, b)")
        old, a, b = level
        if any(not isinstance(x, int) or isinstance(x, bool) for x in level):
            raise ValueError("path coordinates must be integers")
        if old != n or a + b != n or not 1 <= b <= n - 2:
            raise ValueError("invalid or discontinuous split path")
        n = a
    if n > 2:
        raise ValueError("split path does not reach a base degree")
    return path, n


def _logadd(x: float, y: float) -> float:
    return max(x, y) + log1p(exp(-abs(x - y)))


def path_costs(m: int, levels) -> dict:
    """Evaluate additive and minimax stripped costs for one complete path."""
    path, leaf = _validated_path(m, levels)
    additive = minimax = 0.0  # Base cost is one, hence log cost zero.
    outer = 0.0
    largest_local = 0.0
    for n, a, b in reversed(path):
        local = lgamma(b + 1)
        lift = (lgamma(n + 1) - lgamma(a + 1) - local) / 2
        additive = lift + _logadd(additive, local)
        minimax = lift + max(minimax, local)
        outer += lift
        largest_local = max(largest_local, local)
    largest_b = max((b for _, _, b in path), default=1)
    return {
        "levels": len(path), "leaf": leaf, "largest_block": largest_b,
        "log_additive_cost": additive, "log_minimax_cost": minimax,
        "log_outer_index_sqrt": outer,
        "largest_log_local_factorial": largest_local,
        "log_additive_upper_from_minimax": minimax + log(len(path) + 1),
        "architecture_lower_from_max_block": max(
            0.0,
            0.5 * (m * log(m) - m - m * log(largest_b) - log(2)),
            largest_b * (log(largest_b) - 1),
        ),
    }


def exact_telescoping(m: int, levels) -> tuple[int, int]:
    """Return two exact equal integers for tests; never put them in JSON."""
    _degree(m, maximum=MAX_EXACT_DEGREE)
    path, leaf = _validated_path(m, levels)
    product, denominator = 1, factorial(leaf)
    for n, a, b in path:
        product *= comb(n, b)
        denominator *= factorial(b)
    quotient, remainder = divmod(factorial(m), denominator)
    if remainder or quotient != product:
        raise ArithmeticError("exact telescoping identity failed")
    return product, quotient


@dataclass(frozen=True)
class SplitDP:
    """Numerical optima for two recurrences, with reconstructible choices."""

    log_additive: tuple[float, ...]
    log_minimax: tuple[float, ...]
    additive_choices: tuple[int, ...]
    minimax_choices: tuple[int, ...]

    def path(self, n: int, objective: str = "additive") -> tuple[tuple[int, int, int], ...]:
        _degree(n, maximum=len(self.log_additive) - 1)
        if objective not in ("additive", "minimax"):
            raise ValueError("objective must be additive or minimax")
        choices = self.additive_choices if objective == "additive" else self.minimax_choices
        levels = []
        while n > 2:
            b = choices[n]
            levels.append((n, n - b, b))
            n -= b
        return tuple(levels)


def dynamic_program(max_degree: int) -> SplitDP:
    """O(n^2) reference DP, including every b in [1,n-2], not only b<=n/2.

    Additive: C_n = min_b sqrt(binomial(n,b)) * (C_(n-b) + b!).
    Minimax: f_n = min_b (0.5*ln binomial(n,b) + max(f_(n-b), ln b!)).
    Both base costs at n=1,2 are one (zero in logarithms).
    """
    _degree(max_degree, maximum=MAX_DP_DEGREE)
    logs = [0.0] * (max_degree + 1)
    for n in range(1, max_degree + 1):
        logs[n] = logs[n - 1] + log(n)
    additive, minimax = [0.0] * (max_degree + 1), [0.0] * (max_degree + 1)
    add_choices, max_choices = [0] * (max_degree + 1), [0] * (max_degree + 1)
    for n in range(3, max_degree + 1):
        best_add = best_max = float("inf")
        for b in range(1, n - 1):
            lift = (logs[n] - logs[n - b] - logs[b]) / 2
            candidate_add = lift + _logadd(additive[n - b], logs[b])
            candidate_max = lift + max(minimax[n - b], logs[b])
            if candidate_add < best_add:
                best_add, add_choices[n] = candidate_add, b
            if candidate_max < best_max:
                best_max, max_choices[n] = candidate_max, b
        additive[n], minimax[n] = best_add, best_max
    return SplitDP(tuple(additive), tuple(minimax), tuple(add_choices), tuple(max_choices))


def optimization_report(m: int, *, dp_limit: int = 512) -> dict:
    _degree(m)
    _degree(dp_limit, maximum=MAX_DP_DEGREE)
    new, old = optimized_schedule(m), previous_schedule(m)
    records = {}
    for name, path in (("optimized_integer_schedule", new), ("previous_schedule", old)):
        record = path_costs(m, path)
        record["splits"] = [{"n": n, "a": a, "b": b} for n, a, b in path]
        if m <= MAX_EXACT_DEGREE:
            product, quotient = exact_telescoping(m, path)
            record["exact_telescoping_verified"] = product == quotient
            record["exact_outer_index_bit_length"] = product.bit_length()
        records[name] = record
    dp = dynamic_program(min(m, dp_limit))
    n = len(dp.log_additive) - 1
    dp_record = {
        "maximum_degree": n, "log_optimal_additive_cost": dp.log_additive[n],
        "log_optimal_minimax_cost": dp.log_minimax[n],
        "additive_first_block": dp.additive_choices[n],
        "minimax_first_block": dp.minimax_choices[n],
    }
    best_name = min(records, key=lambda name: records[name]["log_additive_cost"])
    return {
        "m": m,
        "scope": "Natural-log costs of stripped recurrences only; not finite-size quantum gate counts.",
        "arithmetic": "Exact integer schedules and telescoping; floating-point logarithmic costs and DP minima.",
        "proved_architecture_optimum": "0.5*m*(ln ln m-ln ln ln m)+O(m)",
        "lower_bound_scope": "Only this sqrt-binomial lifting / factorial-converter recurrence, not all algorithms.",
        "finite_size_caution": "The conservative improved schedule may be slower at bounded degrees; the asymptotic theorem is not a finite-size speedup claim.",
        "asymptotic_comparison_term": (
            0.5 * m * (log(log(m)) - log(log(log(m)))) if m >= 64 else None
        ),
        **records,
        "best_complete_schedule": {
            "name": best_name,
            "log_additive_cost": records[best_name]["log_additive_cost"],
            "selection_scope": "Choose between two complete schedules; do not mix their per-level choices.",
        },
        "bounded_dynamic_program": dp_record,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=512)
    parser.add_argument("--dp-limit", type=int, default=512)
    args = parser.parse_args()
    print(json.dumps(optimization_report(args.m, dp_limit=args.dp_limit), indent=2, allow_nan=False))
