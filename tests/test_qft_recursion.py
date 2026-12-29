"""Small cross-checks of partial CCX optimization, precision and tree accounting."""
from dataclasses import replace
from fractions import Fraction

import pytest

from experiments import axial_lookup, compare_qft, qft_recursion as rec
from experiments import seed_walk_cost as sw
from experiments.direct_clifford_cost import kickback_counts


@pytest.mark.parametrize("n,m", [(35, 2), (100, 4), (301, 9)])
def test_schedule_includes_exactly_the_allocated_error(n, m):
    grid, c = rec._schedule(n, m, rec.EPSILON)
    widths = (grid.width, grid.width, *grid.band_caps)
    total = 4 * m * sum(rec.allowance(v) for v in widths)
    assert total == c.child_steps
    allocations = 4 * m * sum(rec.child_epsilon(rec.EPSILON, v, total) for v in widths)
    assert 7 * allocations / 16 == rec.EPSILON / 8
    assert 7 * rec.EPSILON / 16 == Fraction(1, 1000)


def test_screen_matches_explicit_small_search():
    n, m = 100, 2
    grid, c = rec._schedule(n, m, rec.EPSILON)
    signed = compare_qft.signed_tables(grid, c)[0]
    prices = []
    for moves in (2, 4, 6, 8, 12, 16):
        for q in range(1, c.mode_cap + 1):
            g = sw.estimate(n, m, q, moves, rec.EPSILON, walk="uniform", tables=True)
            assert (g.angle_bits, g.cells) == (c.angle_bits, grid.cells)
            star = rec.gap_logs.plan(n, c.mode_cap, c.bits, c.angle_bits)
            prices.append(star.gates.ccx * g.ticks + signed + compare_qft.particle_walks(g, c))
    assert min(prices) == rec.screen(n, m).ccx == 1_482_749_604


@pytest.mark.parametrize("n", [8, 37, 100])
def test_pruning_matches_every_split(n):
    prices = [rec.screen(n, m) for m in range(2, n + 1)]
    assert rec.optimistic_screen(n) == min(prices, key=lambda x: x.ccx)


@pytest.mark.parametrize("v,bits", [(2, 16), (19, 22), (137, 32), (1003, 35)])
def test_axial_count_keeps_all_non_clifford_gates(v, bits):
    ccx, budget = rec.axial(v, bits)
    exact = axial_lookup.read_cost(v, bits)
    kick, _, kick_ccx = kickback_counts(bits)
    assert ccx == 2 * exact.ccx + kick_ccx
    assert 2 * exact.total + kick.total <= budget


def test_small_result_and_separate_gate_budgets():
    row = rec.row(100)
    assert row["layout"] == row["flat_layout"] == "2x2"
    assert row["partial_ccx"] == row["flat_ccx"] == 1_578_271_724
    assert row["free_children_and_actions_ccx"] < row["partial_ccx"] < row["ccx_budget"]
    assert 15 * row["ccx_budget"] <= row["clifford_t_budget"]
    assert 7 * row["partial_ccx"] <= row["t_budget"] <= row["clifford_t_budget"]
    assert 6 * row["partial_ccx"] <= row["cx_budget"] <= row["clifford_t_budget"]


def test_recurse_only_on_fixed_width_within_tolerance():
    local = rec.screen(100, 2)
    child = rec.optimize(50, 1)
    with pytest.raises(ValueError):
        rec._trial(local, rec.EPSILON, child)  # Would spend a full root error at each child.
    with pytest.raises(ValueError):
        rec._trial(rec.screen(99, 2), rec.EPSILON, replace(child, epsilon=Fraction(1, 10**9)))
    with pytest.raises(ValueError):
        rec.optimize(100, 0)


def test_unrestricted_children_can_win_without_replacing_seeded_calls():
    # Fixed layouts, much cheaper than the full search. The parent has
    # eight unrestricted calls and eight full-width known calls.
    n, m, w = 100_000, 2, 50_000
    grid, c = rec._schedule(n, m, rec.EPSILON)
    assert grid.width == w
    eps = rec.child_epsilon(rec.EPSILON, w, c.child_steps)
    child = rec._trial(rec.screen(w, 5, eps), eps, None)
    local = rec.screen(n, m)
    flat = rec._trial(local, rec.EPSILON, None)
    tree = rec._trial(local, rec.EPSILON, child)
    assert tree.recursive_calls == 4 * m
    ordinary = rec._direct(w, c, n.bit_length() + 2, "ordinary")
    assert flat.ccx - tree.ccx == 4 * m * (ordinary.ccx - child.ccx) > 0
    adapter = 500 * (n.bit_length() + 2) * (w * (w - 1) // 2)
    delta = rec.budget(tree).clifford_t - rec.budget(flat).clifford_t
    assert delta == 4 * m * (rec.budget(child).clifford_t + adapter - ordinary.gates)
