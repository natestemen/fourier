"""Cross-check the complete finite sweep against the older pricing conventions."""
import csv
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from experiments import uniform_particle
from experiments.axial_lookup import reprice
from experiments.direct_clifford_cost import direct_cost
from experiments.local_particle import error_coefficient
from experiments.packed_pulses import limits
from experiments.packed_table_cost import estimate as previous
from experiments.seed_walk_cost import boundary_cost, choices, estimate, precision, sweep
from experiments.shared_table_cost import compare, schedule


@pytest.mark.parametrize("n,m,q", [(8, 2, 1), (1000, 8, 8), (9999, 11, 16)])
def test_budget_covers_either_walk_and_all_boundary_uses(n, m, q):
    sides = [limits(n, m, q, 6, x) for x in (False, True)]
    g = replace(compare(n, m), cells=sum(x.cells for x in sides))
    eps = Fraction(1, 10**6)
    cfg = precision(g, eps)
    b = cfg.angle_bits
    assert replace(cfg, angle_bits=schedule(g).angle_bits) == schedule(g)
    assert 8*(4*cfg.steps+3*(cfg.branches+cfg.uniform+cfg.generators)) <= eps*2**b
    xi = eps/(8*g.cells)
    assert b >= uniform_particle.precision(cfg.mode_cap, cfg.bits, xi).angle_bits
    assert Fraction(error_coefficient(cfg.mode_cap), 1 << b) <= xi/2
    assert boundary_cost(g, cfg) >= 100000*(n.bit_length()+2)*cfg.steps*cfg.mode_cap


def test_all_changes_reprice_shared_logic_consistently():
    args = 10_000, 5, 8, 8
    a = previous(*args)
    b = estimate(*args)
    c = estimate(*args, tables=True)
    d = estimate(*args, walk="local")
    assert (a.cells, a.ticks) == (b.cells, b.ticks) == (c.cells, c.ticks)
    assert b.ordinary+b.known < (a.children*7)//10
    assert b.particles*38 < a.walk_logic + a.walk_rotations
    assert b.geometry <= a.geometry and b.boundary < a.boundary
    assert b.tables < a.tables and b.routing < a.routing and b.controller < a.controller
    assert c.ordinary+c.known < b.ordinary+b.known
    assert replace(c, ordinary=b.ordinary, known=b.known, actions=b.actions) == b
    assert replace(d, particles=b.particles, walk=b.walk) == b
    assert b.total < d.total


@pytest.mark.parametrize("relative", [False, True])
def test_below_10k_is_sensitive_to_public_axial_angles(relative):
    n, s = 9999, 16
    a = estimate(n, 11, 16, 6, relative=relative)
    direct = direct_cost(n, relative=relative, normalize=True)
    assert a.total < direct.generator_rotation_gates
    cheaper = reprice(direct, s, relative, True)
    assert cheaper.total < a.total
    b = estimate(n, 5 if not relative else 6, 17 if not relative else 16, 6,
                 relative=relative, tables=True)
    assert cheaper.total < b.total < a.total


def test_csv_reproduces_totals_and_sampled_advantages():
    path = Path(__file__).resolve().parents[1]/"data"/"seed_walk_cost.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 92
    n_values = {int(row["n"]) for row in rows}
    assert len(n_values) == 23
    seen, first = set(), {}
    for row in rows:
        assert Fraction(row["epsilon"]) == Fraction(1, 1_000_000)
        n, m, q, moves = map(int, (row["n"], row["chunks"], row["block"], row["moves"]))
        assert 2 <= m <= 32 and q in choices(n, m)
        assert moves in (2, 4, 6, 8, 12, 16)
        key = int(row["relative"]), int(row["tables_enabled"])
        seen.add((n, *key))
        names = list(row)
        upper = sum(int(row[name]) for name in names[names.index("ordinary"):names.index("gradient")+1])
        low = int(row["direct_rotation_floor"])
        assert 0 < low < int(row["direct_upper"])
        assert upper == int(row["grid_upper"])
        assert upper/low == float(row["upper_over_direct_floor"])
        if upper < low:
            first[key] = min(n, first.get(key, n))
        if key[1] and n <= 10000:
            assert upper > int(row["direct_upper"])
    assert len(seen) == len(rows)
    assert first == {(0, 0): 6000, (1, 0): 7500, (0, 1): 22500, (1, 1): 22500}


def test_reject_invalid_layout():
    with pytest.raises(ValueError):
        sweep(1)
    with pytest.raises(ValueError):
        estimate(32, 2, 3, 17)
    with pytest.raises(ValueError):
        estimate(32, 2, 3, 2, walk="unsupported")
