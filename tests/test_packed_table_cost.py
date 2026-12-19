"""Composition, precision and finite-price checks for the packed clock."""
import csv
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from math import isqrt
from pathlib import Path

import pytest

from experiments.adjacent_boxes import plan, precision
from experiments.direct_clifford_cost import direct_core, direct_cost
from experiments.normalized_angles import best_rotation
from experiments.packed_pulses import limits
from experiments.packed_table_cost import (
    _bucket, _table, choices, estimate, rotation_floor, sweep,
)
from experiments.shared_table_cost import compare, run_histogram, schedule


def test_shrinking_signed_capacity_preserves_branch_padding():
    for k in (1, 2, 3, 8, 29, 447, 512, 1581):
        for j in range(1, 2049):
            size = _bucket(j, k)
            assert min(k, j) <= size <= k
            assert (size-1).bit_length() == (min(k, j)-1).bit_length()


@pytest.mark.parametrize("policy", ["stream", "fast", "compact"])
def test_signed_price_by_individual_deletions_and_full_clock_precision(policy):
    n, m, q, moves, eps = 135, 4, 3, 4, Fraction(1, 500)
    trial = estimate(n, m, q, moves, eps, policy=policy)
    g = compare(n, m)
    c = schedule(replace(g, cells=trial.cells), eps)
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    assert trial.angle_bits == b >= precision(k, d, eps/(8*trial.cells)).angle_bits
    assert trial.cells <= 6*n*m and trial.ticks >= trial.cells
    assert trial.shape_bits == 4*n*d+2*k*(d+1)
    assert trial.hit_bits == max(limits(n, m, q, moves, v).cells for v in (False, True))
    assert trial.tables == trial.ticks*_table(n, k, d, b, False, policy)[0]
    expected = 0
    for h, copies in run_histogram(g.width):
        for j in range(h, 0, -1):
            price = _table(n, _bucket(j, k), d, b, False, policy, True)[0]
            expected += 4*m*copies*price
    assert trial.signed_tables == expected
    assert trial.total > trial.tables + expected + trial.children


def test_literal_subtotal_is_minimized_independently_of_table_policy():
    n, eps = 42, Fraction(1, 100)
    s = n.bit_length()+2
    totals, floors = [], []
    for m in range(2, 5):
        g = compare(n, m)
        for q in choices(n, m):
            for moves in (4, 8, 16):
                a = estimate(n, m, q, moves, eps)
                c = schedule(replace(g, cells=a.cells), eps)
                b = c.angle_bits
                child = sum(direct_core(v, c.child_bits, c.weight_bits, s=s,
                                        mass=c.child_mass_bits, normalize=True,
                                        one_line=False).generator_rotation_gates
                            for v in (g.width, g.width)+g.band_caps)
                angles = plan(c.mode_cap, c.bits).per_particle*a.ticks*q
                subtotal = (4*m*child + angles*best_rotation(2*b+6, b).total
                            + c.generators*best_rotation(2*s, b, unit_numerator=True).total)
                assert 0 < subtotal < a.total
                totals.append(a.total)
                floors.append(subtotal)
    assert rotation_floor(n, eps, max_chunks=4) == min(floors)
    direct, best = sweep(n, eps, max_chunks=4)
    assert best.total == min(totals)
    assert direct == direct_cost(n, eps, normalize=True)


@pytest.mark.parametrize("relative", [False, True])
def test_small_table_sample_has_strict_separation(relative):
    n = 250_000
    trial = estimate(n, 12, 64, 16, relative=relative, policy="stream")
    direct = direct_cost(n, relative=relative, normalize=True)
    assert trial.mass_bits == 4_603_982
    assert trial.shape_bits + trial.hit_bits + trial.frontier_scratch < 36_000_000
    assert trial.total < direct.generator_rotation_gates < direct.total
    assert trial.table_type == "streamed"


def test_csv_compares_identical_baselines_and_prices_all_work():
    path = Path(__file__).resolve().parents[1]/"data"/"packed_table_cost.csv"
    with path.open() as f:
        data = list(csv.DictReader(f))
    assert Counter((row["relative"], row["policy"]) for row in data) == {
        (flag, policy): 16 for flag in ("0", "1") for policy in ("fast", "compact", "stream")}
    direct, first = {}, {}
    for row in data:
        n, m = int(row["n"]), int(row["chunks"])
        assert Fraction(row["epsilon"]) == Fraction(1, 1_000_000)
        names = list(row)
        gates = sum(int(row[name]) for name in names[names.index("children"):names.index("gradient")+1])
        assert gates == int(row["grid_upper"])
        floor, upper, low = map(int, (row["direct_rotation_floor"], row["direct_upper"],
                                     row["min_grid_rotation_floor"]))
        assert 0 < low < gates and 0 < floor < upper
        assert gates/floor == float(row["upper_over_direct_floor"])
        assert direct.setdefault((n, row["relative"]), (floor, upper, low)) == (floor, upper, low)
        assert 2 <= m <= 64
        assert int(row["block"]) in choices(n, m)
        assert int(row["shape_bits"]) == 4*n*(2*n).bit_length() + 2*(
            1+(isqrt(1+8*n)-1)//2)*((2*n).bit_length()+1)
        if gates < floor:
            key = row["relative"], row["policy"]
            first[key] = min(n, first.get(key, n))
        if n <= 10_000:
            assert low > upper
    assert first == {("0", "fast"): 125000, ("1", "fast"): 175000,
                     ("0", "compact"): 175000, ("1", "compact"): 200000,
                     ("0", "stream"): 250000, ("1", "stream"): 250000}


def test_bad_inputs():
    with pytest.raises(ValueError):
        estimate(8, 2, 10, 1)
    with pytest.raises(ValueError):
        estimate(8, 2, 1, 0)
    with pytest.raises(ValueError):
        estimate(8, 2, 1, 1, policy="unknown")
    with pytest.raises(ValueError):
        sweep(8, max_chunks=1)
