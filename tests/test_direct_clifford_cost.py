from fractions import Fraction
from math import ceil, isqrt, pi, sqrt
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from alternative_qft_probe import add_row, addable_rows, partitions, tableaux  # noqa: E402
from direct_clifford_cost import (  # noqa: E402
    _GRADIENT_BASIS, _blocks, _state_error_squared, direct_core, direct_cost, finish_branch,
    gradient_cost, kickback_cost, kickback_ry, rotation_cost, start_branch,
)
from exterior_angles import _compute  # noqa: E402
from finite_gate_lowering import GridSynthesizer, lower_circuit, ry_matrix  # noqa: E402
from reversible_gate_ir import BooleanBuilder, Circuit, Gate, basis_index  # noqa: E402


@pytest.mark.parametrize("width,bits", [(1, 1), (3, 2), (7, 5)])
@pytest.mark.parametrize("unit", [True, False])
def test_rotation_price_matches_the_full_emitted_arithmetic(width, bits, unit):
    c = Circuit()
    a, d = c.allocate(width), c.allocate(width)
    target, enable = c.allocate(2)
    gradient = c.allocate(bits + 2)
    b = BooleanBuilder(c)
    word, _, _ = _compute(b, (1,) if unit else a, d, bits)
    kickback_ry(c, word, target, enable, gradient)
    b.uncompute()
    plan = lower_circuit(c)
    actual = rotation_cost(width, bits, unit_numerator=unit)
    relaxed = rotation_cost(width, bits, unit_numerator=unit, relative=True)
    ccx = sum(g.op == "ccx" for g in b.compute_gates)
    assert actual.total - relaxed.total == 12*ccx
    assert actual.t_count - relaxed.t_count == 6*ccx
    assert actual.total == plan.elementary_gate_count
    assert actual.t_count == plan.gate_counts["t"] + plan.gate_counts["tdg"]


def test_signed_kickback_preserves_the_gradient_and_erases_scratch_on_both_columns():
    bits, size = 2, 16
    c = Circuit()
    word = c.allocate(bits + 1)
    target, enable = c.allocate(2)
    gradient = c.allocate(bits + 2)
    kickback_ry(c, word, target, enable, gradient)
    assert kickback_cost(bits).total == 36*(bits+2) + 8 + 30*(bits+1)
    phases = np.exp(-2j*pi*np.arange(size)/size)/sqrt(size)
    for angle in range(2**bits + 1):
        for active in (0, 1):
            for col in (0, 1):
                def index(t, x):
                    return basis_index([(word, angle), ((target,), t),
                                        ((enable,), active), (gradient, x)])

                got = c.simulate({index(col, x): amp for x, amp in enumerate(phases)})
                matrix = ry_matrix(active * angle * pi / 2**bits)
                expected = {index(t, x): matrix[t, col] * amp
                            for t in (0, 1) for x, amp in enumerate(phases)}
                assert sum(abs(got.get(i, 0)-expected.get(i, 0))**2
                           for i in got.keys() | expected.keys()) < 1e-25


def test_preparation_has_negative_fourier_sign_at_each_bit():
    c = Circuit()
    c.append(_GRADIENT_BASIS)
    for j in range(8):
        angle = pi / 2**j
        u, v = ry_matrix(angle)[:, 0]
        result = c.simulate({1: u, 3: v})
        np.testing.assert_allclose(result[3] / result[1], np.exp(-1j*angle), atol=1e-15)


def test_integer_state_certificate_includes_phase_and_all_grid_instructions():
    assert _state_error_squared((Gate("h", (1,)),), 1) < Fraction(1, 1 << 450)
    flip = (Gate("h", (1,)), Gate("z", (1,)))
    assert _state_error_squared(flip, 1) >= 2
    word = tuple(Gate(g, (1,)) for g in ("h", "t", "sdg", "x", "z", "tdg", "s"))
    word += (Gate("cx", (0, 1)),)
    c = Circuit()
    c.append(word)
    state = c.simulate({1: 1})
    exact = ry_matrix(pi/8)[:, 0]
    discrepancy = sum(abs(state.get(2*i+1, 0)-exact[i])**2 for i in (0, 1))
    assert float(_state_error_squared(word, 3)) == pytest.approx(discrepancy, abs=1e-14)
    count = gradient_cost(60, Fraction(1, 10**6))
    assert count.total > count.t_count > 0


def test_gradient_cost_rejects_an_incorrect_word_even_if_backend_accepts(monkeypatch):
    monkeypatch.setattr(GridSynthesizer, "synthesize",
                        lambda *_: SimpleNamespace(controlled_word=()))
    with pytest.raises(ArithmeticError, match="certification"):
        gradient_cost(7, Fraction(1, 23))


@pytest.mark.parametrize("m", range(2, 9))
def test_attachment_is_a_bijection_including_the_nonblank_source_sector(m):
    # Build the reversible scans, with no rotations between them. All
    # active ordinals can occur there, including on inverse columns.
    s, digits = m.bit_length()+2, ceil(sqrt(2*m)).bit_length()
    k = 1 << digits
    c = Circuit()
    records = [(c.allocate(1)[0], c.allocate(s), c.allocate(s)) for _ in range(k)]
    last, added, ordinal = (c.allocate(s), c.allocate(s)), c.allocate(s), c.allocate(digits)
    enabled = start_branch(c, added)
    finish_branch(c, enabled, records, ordinal, added, last)
    back = c.inverse()
    assert lower_circuit(c).elementary_gate_count <= 500*s*k

    for shape in partitions(m-1):
        rows = addable_rows(shape)
        columns = {r: add_row(shape, r)[r-1] for r in rows}
        table = 0
        for row, (flag, r, col) in zip(rows, records):
            table |= basis_index([((flag,), 1), (r, row), (col, columns[row])])
        target = {(q, a) for a in rows for q in tableaux(add_row(shape, a))}
        source_a = {(p + (0,), 0, j) for p in tableaux(shape) for j in range(len(rows))}
        source_b = {(q, a, 0) for q, a in target if q[-1] != a}
        reached = set()
        for q, a, j in source_a | source_b:
            y = q[-1]
            start = table | basis_index([(last[0], y), (last[1], q.count(y) if y else 0),
                                         (added, a), (ordinal, j)])
            new, r = (q, a) if a else (q[:-1] + (rows[j],), rows[j])
            reached.add((new, r))
            end = table | basis_index([(last[0], new[-1]), (last[1], new.count(new[-1])),
                                       (added, r)])
            assert c.simulate_basis(start) == (end, 1)
            assert back.simulate_basis(end) == (start, 1)
        assert len(reached) == len(source_a) + len(source_b)
        assert reached == target


def test_representative_pair_tree_prepares_and_preserves_the_entire_active_sector():
    capacity = 16
    for k in range(1, capacity+1):
        masses = np.array([i+1 if i < k else 0 for i in range(capacity)])
        matrix = np.eye(capacity, dtype=complex)
        for depth in range(capacity.bit_length()-1):
            width = capacity >> depth
            for i in range(0, capacity, width):
                j = i + width//2
                left, right = sum(masses[i:j]), sum(masses[j:i+width])
                if right:
                    assert i < j < k
                    angle = 2*np.arctan2(sqrt(right), sqrt(left))
                    matrix[[i, j]] = ry_matrix(angle) @ matrix[[i, j]]
        np.testing.assert_allclose(matrix[:, 0], np.sqrt(masses/sum(masses)), atol=1e-15)
        np.testing.assert_array_equal(matrix[k:], np.eye(capacity)[k:])
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(capacity), atol=1e-15)


def test_grouped_counts_match_the_per_level_schedule_and_fixed_width_interface():
    n = 3001
    levels = []
    for first, last, r, k, d, records in _blocks(n):
        assert last >= first
        levels.extend([(r, k, d, records)] * (last-first+1))
    assert levels == [(ceil(sqrt(m)), 1 << ceil(sqrt(2*m)).bit_length(),
                       1 << m.bit_length(), 1 << (2*m-1).bit_length())
                      for m in range(2, n+1)]
    p, b, s, mass = 6, 9, 16, 19
    core = direct_core(n, p, b, s=s, mass=mass)
    assert core.generator_calls == sum((2*(isqrt(m-1)+1)+1)*(m-1) for m in range(2, n+1))
    assert core.generator_rotation_gates == core.generator_calls * rotation_cost(2*s, p, unit_numerator=True).total
    assert core.generators > core.generator_rotation_gates
    assert core.gradient == 0
    assert core.total - direct_core(n, p, b, s=s, mass=mass, one_line=False).total == (
        500*s*(n*(n-1)//2))
    for kwargs in ({"s": 2}, {"mass": b}):
        with pytest.raises(ValueError, match="insufficient"):
            direct_core(n, p, b, **kwargs)


def test_full_direct_precision_has_slack_even_for_both_column_directions():
    n, epsilon = 100, Fraction(1, 10**6)
    cost = direct_cost(n, epsilon)
    k, d = 1 << ceil(sqrt(2*n)).bit_length(), 1 << n.bit_length()
    eta = epsilon / (4*n*(4*ceil(sqrt(n))+1))
    assert Fraction(2*k*(k-1), 1 << cost.weight_bits) < (eta/8)**2
    assert Fraction(2*(k+n+d-2), 1 << cost.angle_bits) < eta/8
    assert cost.total == direct_core(n, cost.angle_bits, cost.weight_bits).total + cost.gradient
    assert cost.gradient == gradient_cost(cost.angle_bits, epsilon).total
    assert cost.generator_rotation_gates < cost.generators < cost.total
    assert direct_cost(1).generator_calls == 0
    with pytest.raises(ValueError):
        direct_cost(n, Fraction(2, 3))
