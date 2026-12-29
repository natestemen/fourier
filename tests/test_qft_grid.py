"""End-to-end identities for the public capacity schedule and grid ledger."""
import csv
from fractions import Fraction
from itertools import permutations
from math import ceil, isqrt, pi, sin, sqrt

import numpy as np
import pytest

from experiments import alternative_qft_probe as probe
from experiments import qft_grid as grid, qft_placement as placement
from experiments import qft_hybrid as hybrid
from experiments.qft_base import DATA, SIZES
from experiments.qft_recursion import _schedule
from experiments.reversible_gate_ir import Circuit, basis_index


def test_boundary_placement_gates_and_phase():
    for h in range(1, 6):
        for negative in (True, False):
            s = h.bit_length()+2
            circuit = Circuit()
            size = circuit.allocate(s)
            words = tuple(circuit.allocate(s) for _ in range(h))
            placement.emit(circuit, words, size, negative)
            assert 8*circuit.gate_counts.get("ccx", 0) <= placement.budget(s, h*h)
            inverse = circuit.inverse()
            for a in range(h+1):
                for p in permutations(range(1, a+1)):
                    ranks = tuple(1+sum(y < x for y in p[:i]) for i, x in enumerate(p))
                    parity = sum(i+1-x for i, x in enumerate(ranks)) % 2
                    phase = -1 if negative and parity else 1
                    initial = basis_index([(size, a), *zip(words, p)])
                    target = basis_index([(size, a), *zip(words, ranks)])
                    # Compares every physical wire, including the inactive tail.
                    assert circuit.simulate_basis(initial) == (target, phase)
                    assert inverse.simulate_basis(target) == (initial, phase)


def test_shape_and_row_adapters():
    for n in range(9):
        for shape in probe.partitions(n):
            for t in probe.tableaux(shape):
                contents = probe.contents(t)
                assert grid.rows_from_contents(contents) == t
                x, y = (0,), ()
                for c in contents:
                    x, y = grid.update_corners(x, y, c)
                assert x == tuple(sorted((shape[j-1] if j <= len(shape) else 0)+1-j
                                         for j in probe.addable_rows(shape)))
                assert y == tuple(sorted(length-i for i, length in enumerate(shape, 1)
                                         if i == len(shape) or length > shape[i]))
                for c in reversed(contents):
                    y, x = grid.update_corners(y, x, c)
                assert (x, y) == ((0,), ())


def _uniform(m):
    """Full extension to every binary digit, padded or active."""
    p = (m-1).bit_length()
    u = np.eye(1 << p)
    for j in range(p):
        partial = 0
        for prefix in range(1 << j):
            a, b = grid.uniform_split(m, prefix, p-j)
            if not b:
                continue
            if a == b:
                split = np.array([[1, 1], [1, -1]])/sqrt(2)
            else:
                partial += 1
                split = np.array([[sqrt(a), -sqrt(b)], [sqrt(b), sqrt(a)]])/sqrt(a+b)
            for i in range(a):
                left = 2*prefix*a+i
                u[[left, left+a]] = split @ u[[left, left+a]]
        assert partial <= 1
    return u


def test_uniform():
    for m in range(2, 66):
        u = _uniform(m)
        np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=1e-13)
        np.testing.assert_allclose(u[:m, 0], 1/sqrt(m), atol=1e-13)
        np.testing.assert_array_equal(u[m:, 0], 0)


@pytest.mark.parametrize("m", range(2, 7))
def test_amplified_child_on_all_columns(m):
    c, mixer = grid.waves(m), _uniform(m).T
    a = sqrt(m)*sin(pi/(2*c))
    for shape in probe.partitions(m-1):
        d, n = probe.dimension(shape), m*probe.dimension(shape)
        # Columns of Grow, then the descending conditional ladder.
        state = np.zeros((len(mixer), n, n))
        offset = 0
        for r in probe.addable_rows(shape):
            mu = probe.add_row(shape, r)
            words = probe.tableaux(mu)
            cols = [words.index(p+(r,)) for p in probe.tableaux(shape)]
            block = np.eye(len(words))[:, cols]*sqrt(len(words)/n)
            for digit in reversed(range(m)):
                if digit < m-1:
                    block = probe.young_generator(mu, digit+1) @ block
                state[digit, offset:offset+len(words), digit*d:(digit+1)*d] = block
            offset += len(words)
        mixed = (mixer @ state.reshape(len(mixer), -1)).reshape(-1, n)
        launch = np.vstack([a*mixed, sqrt(1-a*a)*mixed])
        np.testing.assert_allclose(launch.T @ launch, np.eye(n), atol=1e-13)
        # U(2 P_in - I)U^dag is the reflection about the launch columns.
        current = launch.copy()
        for _ in range((c-1)//2):
            current[:n] *= -1
            current = 2*launch @ (launch.T @ current)-current
        np.testing.assert_allclose(current[:n], probe.induction_reference(shape), atol=1e-12)
        np.testing.assert_allclose(current[n:], 0, atol=1e-12)


@pytest.mark.parametrize("v", [2, 3, 9, 16, 37, 120])
def test_attempts_and_price_against_literal_schedule(v):
    eta = Fraction(1, 2000000)
    child = grid.child(v, eta)
    w, b = (2*v).bit_length(), child.bits
    actual = [(m, k, c) for l, h, k, c in grid.level_blocks(v) for m in range(l, h+1)]
    young = units = control = 0
    for m, k, c in actual:
        assert k == (isqrt(8*(m-1)+1)+1)//2
        assert c % 2 and 49*(c-2)**2 < 121*m <= 49*c*c
        for i in range(1, m):
            table = grid.tabs._read(min(v-1, (1 << i.bit_length())-1), b)
            young += c*(table.toffoli+12*w+4*b+24)
        units += c*(4*(m+(m-1).bit_length()) + 5*ceil(sqrt(k)))
        control += c*(m-1).bit_length()
    assert [m for m, _, _ in actual] == list(range(2, v+1))
    assert eta*(1 << (b-1)) < units <= eta*(1 << b)
    assert child.young == young and child.controlled_h == control


def test_grid_sweep_and_component_budgets():
    for name in ("fixed.csv", "grid.csv"):
        with (DATA/name).open() as handle:
            rows = list(csv.DictReader(handle))
        assert [int(r["n"]) for r in rows] == [n for n in SIZES for _ in range(2)]
        for r in rows:
            n, m, q, moves = (int(r[k]) for k in ("n", "chunks", "block", "moves"))
            retained = r["policy"] == "retain"
            g, cfg = _schedule(n, m, grid.EPS)
            assert int(r["ticks"]) == grid._ticks(n, m, q, moves)
            assert cfg.angle_bits == int(r["grid_bits"])
            assert int(r["decoder"]) == grid.decoder(n, moves, retained)[0]*int(r["ticks"])
            assert g.cells*8*grid.walk.error_coefficient(cfg.mode_cap, cfg.bits) <= grid.EPS*2**cfg.angle_bits
            subtotal = sum(int(r[k]) for k in ("star", "signed", "walks", "actions",
                           "child_young", "child_growth", "child_control", "placements", "adapters", "decoder"))
            rest = sum(int(v) for k, v in r.items() if k.endswith("_clifford_t") and not k.startswith("gradient"))
            assert int(r["subtotal"]) == subtotal
            assert int(r["total_class"]) == subtotal + rest//15
            assert int(r["total_class"])/int(r["rrz_class"]) == float(r["over_rrz"])
            if n <= 1000:
                priced = grid.grid_row(n, m, retained, (moves, q) if name == "fixed.csv" else None)
                assert priced["total_class"] == int(r["total_class"])
                assert priced["t_budget"]+int(r["gradient_t"]) == int(r["t_budget"])
                assert priced["two_qubit_budget"]+int(r["gradient_cx"]) == int(r["two_qubit_budget"])


def test_recursive_trial_and_adapter():
    flat = hybrid.trial(100, 2, True, grid.EPS, 1, 16, (4, 5))
    extra = hybrid.trial(100, 2, True, grid.EPS, 2, 16, (4, 5))
    assert flat == extra  # at tiny sizes every child prefers the direct base
    assert hybrid._adapt(flat, 50).total == flat.total+50
    with pytest.raises(ValueError):
        hybrid.trial(100, 2, True, grid.EPS, 0, 16, (4, 5))


def test_replace_both_chunk_and_band_children(monkeypatch):
    n, m = 100, 2
    g, c = _schedule(n, m, grid.EPS)
    flat = hybrid.trial(n, m, True, grid.EPS, 1, 2, (4, 5))
    costs = [hybrid.direct(v, grid.EPS*grid.allowance(v)/(8*c.child_steps))
             for v in (g.width, g.width, *g.band_caps)]
    seen = []

    def cheap(v, retain, eps, depth, cutoff):
        seen.append(v)
        assert 7*eps/16 == grid.EPS*grid.allowance(v)/(8*c.child_steps)
        return hybrid.Plan(3, 4, 5, 100, 1, 1, "example")

    monkeypatch.setattr(hybrid, "nested", cheap)
    plan = hybrid.trial(n, m, True, grid.EPS, 2, 2, (4, 5))
    assert seen == [g.width, *g.band_caps]
    assert plan.total == flat.total-4*m*sum(p.total-3 for p in costs)
    assert plan.t == flat.t-4*m*sum(p.t-4 for p in costs)
    assert plan.two_qubit == flat.two_qubit-4*m*sum(p.two_qubit-5 for p in costs)
    assert plan.bits == 100 and plan.depth == 2 and plan.grids == 1+4*m*len(costs)


def test_hybrid_table():
    with (DATA/"hybrid.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["n"]) for r in rows] == [n for n in SIZES for _ in range(2)]
    for row in rows:
        n = int(row["n"])
        root = hybrid.direct(n, 6*grid.EPS/16)
        assert root.total+hybrid.input_ands(n) == int(row["direct_class"])
        assert int(row["grid_class"]) <= int(row["flat_class"])
        assert min(int(row[k]) for k in ("direct_class", "grid_class")) == int(row["total_class"])
