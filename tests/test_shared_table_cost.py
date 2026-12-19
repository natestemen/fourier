"""Test the count interfaces and precision allocation of a finite grid."""
from collections import Counter
from csv import DictReader
from fractions import Fraction
from math import isqrt
from pathlib import Path

import pytest

from experiments.adjacent_boxes import precision
from experiments.direct_clifford_cost import direct_cost
from experiments.direct_qft_precision_schedule import column_precision_schedule
from experiments.normalized_masses import Layout, table_cost, table_space
from experiments.shared_table_cost import grid_cost, run_histogram, schedule, sweep
from experiments.slab_crossover import compare
from experiments.slab_sensitivity import budget


def test_both_orientations_and_bottom_truncation():
    for w in range(1, 129):
        counter = Counter(w//i for i in range(1, w+1))
        for j in range(w.bit_length()):
            start = 1 << j
            for c in range(1, w//start+1):
                counter[sum(i*c <= w for i in range(start, 2*start))] += 1
        assert dict(run_histogram(w)) == counter


@pytest.mark.parametrize("n,m", [(2, 2), (57, 4), (512, 9), (250000, 8), (1250000, 12)])
def test_independent_angle_and_error_budgets(n, m):
    eps = Fraction(1, 10**6)
    other = budget(n, m)
    grid = other.grid
    c = schedule(grid, eps)
    assert c.branches == other.signed
    assert c.uniform == other.placement + grid.digits
    assert c.generators == grid.unsorts + grid.band_actions + grid.chunk_actions
    ext = precision(c.mode_cap, c.bits, eps/(8*grid.cells))
    assert c.angle_bits >= ext.angle_bits
    assert Fraction(4*c.steps + 3*(c.branches+c.uniform+c.generators), 1 << c.angle_bits) <= eps/8
    used = 0
    for v in (grid.width, grid.width)+grid.band_caps:
        if v > 1:
            child = column_precision_schedule(v, eps/(8*c.child_steps))
            assert child.angle_bits+2 <= c.child_bits
            assert child.weight_bits <= c.weight_bits
            assert child.corner_capacity.bit_length()+c.weight_bits <= c.child_mass_bits
        used += 4*m*v*(4*(isqrt(v-1)+1)+1)
    assert used == c.child_steps


def test_finite_table_example_and_resource_units():
    L = Layout(1581, 22, 80)
    assert L.p == 96 and L.mass == 169
    assert table_space(L) == 47_741_666_429
    assert table_cost(L).total == 1_646_399_760_656
    assert table_cost(L).t_count == 7*93_874_518_220
    assert table_cost(L).relative_total < table_cost(L).total


def test_both_compilers_apply_the_same_phase_option():
    eps = Fraction(1, 1000)
    n = 18
    direct, a, cheap = sweep(n, eps, 5)
    rel_direct = direct_cost(n, eps, relative=True)
    b = grid_cost(n, a.chunks, eps, relative=True)
    assert a.schedule == b.schedule
    assert b.total < a.total
    assert rel_direct.generator_rotation_gates < direct.generator_rotation_gates
    assert rel_direct.total < direct.total
    assert b.gradient == a.gradient
    assert b.tables < a.tables and b.children < a.children and b.actions < a.actions
    assert b.walk_logic == a.walk_logic
    assert cheap.kernel_floor <= a.kernel_floor < a.total
    assert a.total == min(grid_cost(n, m, eps).total for m in range(2, 6))
    assert b.kernel_floor < b.total


def test_invalid_inputs():
    for eps in [0, 1, -1]:
        with pytest.raises(ValueError):
            schedule(compare(2, 2), eps)
    with pytest.raises(ValueError):
        sweep(5, max_chunks=1)


@pytest.mark.parametrize("relative,m", [(False, 12), (True, 13)])
def test_large_grid_ceiling_strictly_below_literal_direct_rotation_count(relative, m):
    # The backend can return slightly different certified gradient words.
    # The comparison, including the full charge for that word, has slack.
    n = 1_250_000
    grid = grid_cost(n, m, relative=relative)
    direct = direct_cost(n, relative=relative)
    assert 0 < grid.gradient < 100_000
    assert 96*direct.generator_rotation_gates < 100*grid.total < 97*direct.generator_rotation_gates
    assert grid.tables > grid.children > grid.walk_rotations > grid.walk_logic
    assert grid.schedule.mode_cap == 1581
    assert grid.schedule.angle_bits == 80


def test_recorded_prices_sum_and_separate_both_compilers():
    path = Path(__file__).resolve().parents[1]/"data"/"shared_table_cost.csv"
    with path.open() as f:
        rows = list(DictReader(f))
    assert Counter(row["compiler"] for row in rows) == {"exact": 11, "relative": 11}
    for row in rows:
        n = int(row["n"])
        fields = list(row)
        total = sum(int(row[key]) for key in fields[fields.index("children"):fields.index("gradient")+1])
        assert total == int(row["grid_upper"])
        direct = int(row["direct_rotation_floor"])
        assert direct < int(row["direct_upper"])
        assert round(total/direct, 5) == float(row["upper_over_direct_floor"])
        assert (total < direct) == (n >= 1_250_000)
        assert (float(row["min_floor_over_direct_upper"]) > 1) == (
            n <= (500_000 if row["compiler"] == "exact" else 250_000))
