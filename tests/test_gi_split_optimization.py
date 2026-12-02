"""Independent bounded checks for the stripped split-optimization recurrence."""

from math import comb, factorial, log, sqrt
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_split_optimization import (  # noqa: E402
    MAX_DEGREE, MAX_DP_DEGREE, MAX_EXACT_DEGREE, dynamic_program,
    exact_telescoping, optimization_report, optimized_schedule,
    optimized_split, path_costs,
)


def _all_paths(n):
    if n <= 2:
        yield ()
    else:
        for b in range(1, n - 1):
            for tail in _all_paths(n - b):
                yield ((n, n - b, b),) + tail


def _direct_costs(path):
    additive = minimax = 1.0
    for n, _, b in reversed(path):
        multiplier = sqrt(comb(n, b))
        additive = multiplier * (additive + factorial(b))
        minimax = multiplier * max(minimax, factorial(b))
    return log(additive), log(minimax)


@pytest.mark.parametrize("m", range(1, 11))
def test_dynamic_program_against_every_small_path(m):
    dp = dynamic_program(m)
    costs = [_direct_costs(path) for path in _all_paths(m)]
    assert dp.log_additive[m] == pytest.approx(min(x[0] for x in costs))
    assert dp.log_minimax[m] == pytest.approx(min(x[1] for x in costs))


def test_closed_cases_distinguish_additive_and_minimax_optimizers():
    dp = dynamic_program(5)
    assert dp.log_additive[1:3] == (0.0, 0.0)
    assert dp.log_minimax[1:3] == (0.0, 0.0)
    assert dp.log_additive[3] == pytest.approx(log(2 * sqrt(3)))
    assert dp.log_minimax[3] == pytest.approx(log(sqrt(3)))
    assert dp.log_additive[4] == pytest.approx(log(3 * sqrt(6)))
    assert dp.log_minimax[4] == pytest.approx(log(sqrt(12)))
    assert dp.additive_choices[4] == 2
    assert dp.minimax_choices[4] == 1


@pytest.mark.parametrize("objective", ["additive", "minimax"])
def test_reconstruction_recovers_the_dynamic_program(objective):
    dp = dynamic_program(256)
    values = dp.log_additive if objective == "additive" else dp.log_minimax
    for n in range(1, 257):
        path = dp.path(n, objective)
        costs = path_costs(n, path)
        assert costs[f"log_{objective}_cost"] == pytest.approx(values[n], abs=1e-10)
        assert costs["log_minimax_cost"] <= costs["log_additive_cost"] + 1e-10
        assert costs["log_additive_cost"] <= costs["log_additive_upper_from_minimax"] + 1e-10


@pytest.mark.parametrize("m", [1, 2, 3, 4, 63, 64, 65, 128, 1000, 10000, 1_000_000])
def test_integer_schedule_and_complete_paths(m):
    path = optimized_schedule(m)
    costs = path_costs(m, path)
    assert sum(b for _, _, b in path) + costs["leaf"] == m
    for n, a, b in path:
        assert a + b == n and 1 <= b <= a
        k = (n - 1).bit_length()
        expected = n // k if n < 64 else max(1, n * (k.bit_length() - 1) // (8 * k))
        assert b == expected
    assert costs["log_minimax_cost"] >= costs["architecture_lower_from_max_block"] - 1e-7
    assert costs["log_additive_cost"] <= costs["log_additive_upper_from_minimax"] + 1e-7


def test_integer_split_has_the_claimed_analytic_bounds():
    degrees = list(range(64, 16385))
    degrees += [n for k in range(7, 20) for n in (2 ** k - 1, 2 ** k, 2 ** k + 1)]
    degrees += [MAX_DEGREE]
    for n in degrees:
        b, k = optimized_split(n), (n - 1).bit_length()
        h = k.bit_length() - 1
        assert n * h >= 16 * k  # Unrounded split is >=2.
        assert 2 * b * 8 * k >= n * h  # Flooring loses at most a factor two.
        scale = n * log(log(n)) / log(n)
        assert scale / 64 <= b <= scale / 4
        assert b <= n / 4


@pytest.mark.parametrize("m", [1, 2, 3, 8, 63, 64, 128, 1000, 2000])
def test_exact_telescoping_without_serializing_large_integers(m):
    path = optimized_schedule(m)
    product, telescoped = exact_telescoping(m, path)
    direct, denominator = 1, factorial(path[-1][1] if path else m)
    for n, _, b in path:
        direct *= comb(n, b)
        denominator *= factorial(b)
    assert product == telescoped == direct
    assert product * denominator == factorial(m)
    assert log(product) / 2 == pytest.approx(path_costs(m, path)["log_outer_index_sqrt"])


@pytest.mark.parametrize("m", range(3, 10))
def test_every_small_path_satisfies_architecture_certificates(m):
    for path in _all_paths(m):
        costs = path_costs(m, path)
        assert costs["log_additive_cost"] == pytest.approx(_direct_costs(path)[0])
        assert costs["log_minimax_cost"] == pytest.approx(_direct_costs(path)[1])
        assert costs["log_minimax_cost"] >= costs["log_outer_index_sqrt"] - 1e-12
        assert costs["log_minimax_cost"] >= costs["largest_log_local_factorial"] - 1e-12
        assert costs["log_minimax_cost"] >= costs["architecture_lower_from_max_block"] - 1e-12


@pytest.mark.parametrize("m", [1, 2, 3, 64, 256, 10000])
def test_report_compares_schedules_and_bounded_dp_with_explicit_scope(m):
    report = optimization_report(m, dp_limit=128)
    assert report["bounded_dynamic_program"]["maximum_degree"] == min(m, 128)
    assert "not finite-size quantum gate counts" in report["scope"]
    assert "not all algorithms" in report["lower_bound_scope"]
    assert "may be slower" in report["finite_size_caution"]
    best = report["best_complete_schedule"]
    assert best["log_additive_cost"] == min(
        report[name]["log_additive_cost"]
        for name in ("optimized_integer_schedule", "previous_schedule")
    )
    assert best["log_additive_cost"] == report[best["name"]]["log_additive_cost"]
    for name in ("optimized_integer_schedule", "previous_schedule"):
        r = report[name]
        assert r["log_additive_cost"] >= r["log_minimax_cost"] - 1e-10
        if m <= MAX_EXACT_DEGREE:
            assert r["exact_telescoping_verified"]
            assert r["exact_outer_index_bit_length"] >= 1
        else:
            assert "exact_telescoping_verified" not in r
        assert "exact_outer_index_product" not in r
        if m <= 128:
            assert report["bounded_dynamic_program"]["log_optimal_additive_cost"] <= r["log_additive_cost"] + 1e-10


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, float("nan"), "64"])
def test_degree_type_guards(bad):
    for function in (optimized_split, optimized_schedule, dynamic_program, optimization_report):
        with pytest.raises(ValueError):
            function(bad)


def test_size_objective_and_path_guards():
    with pytest.raises(ValueError, match="guard"):
        optimized_schedule(MAX_DEGREE + 1)
    with pytest.raises(ValueError, match="guard"):
        dynamic_program(MAX_DP_DEGREE + 1)
    with pytest.raises(ValueError, match="guard"):
        exact_telescoping(MAX_EXACT_DEGREE + 1, ())
    for n in (1, 2):
        with pytest.raises(ValueError, match="base"):
            optimized_split(n)
    dp = dynamic_program(8)
    with pytest.raises(ValueError, match="objective"):
        dp.path(8, "unknown")
    with pytest.raises(ValueError, match="guard"):
        dp.path(9)
    for path in ((), ((4, 3, 2),), ((4, 1, 3),), ((4, 2, True),), ((4, 2),)):
        with pytest.raises(ValueError):
            path_costs(4, path)
