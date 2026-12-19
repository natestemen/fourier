"""Cross-check the logical split against literal tapes and finite lowering."""
from fractions import Fraction
from math import isqrt

import pytest

from experiments import axial_lookup
from experiments.direct_clifford_cost import (
    angle_tape, direct_core, gradient_counts, kickback_ry,
)
from experiments.direct_kernels import CX_PER_CCX, cordic, rotations
from experiments.exterior_angles import _compute
from experiments.finite_gate_lowering import lower_circuit
from experiments.normalized_angles import best_rotation, normalized_word
from experiments.reversible_gate_ir import BooleanBuilder, Circuit


@pytest.mark.parametrize("width,bits", [(1, 1), (8, 4), (25, 2)])
@pytest.mark.parametrize("unit", [True, False])
def test_chosen_tape_matches_emission(width, bits, unit):
    c = Circuit()
    a, d = c.allocate(width), c.allocate(width)
    target, enable = c.allocate(2)
    g = c.allocate(bits+2)
    initial = c.qubit_count
    b = BooleanBuilder(c)
    a = (1,) if unit else a
    tape = cordic(width, bits, unit)
    if tape == angle_tape(width, bits, unit):
        word = _compute(b, a, d, bits)[0]
    else:
        word = normalized_word(b, a, d, bits)
    assert c.qubit_count-initial == tape.scratch
    assert (tape.cx, tape.ccx) == (c.gate_counts["cx"], c.gate_counts["ccx"])
    kickback_ry(c, word, target, enable, g)
    b.uncompute()
    plan = lower_circuit(c)
    assert plan.elementary_gate_count == best_rotation(width, bits, unit_numerator=unit).total
    assert CX_PER_CCX == 6
    assert plan.gate_counts["cx"] == c.gate_counts["cx"] + 6*c.gate_counts["ccx"]


@pytest.mark.parametrize("tables", [True, False])
def test_repeated_counts_with_one_gradient_and_one_tape_per_branch(tables):
    n, p, b = 23, 5, 9
    eps = Fraction(1, 10)
    s, u = n.bit_length()+2, b+1+(isqrt(2*n-1)+1).bit_length()
    result = rotations(n, p, b, eps, tables=tables)
    core = direct_core(n, p, b, normalize=True)
    assert result.axial_table == tables
    assert result.young_calls == core.generator_calls
    if tables:
        c = Circuit()
        axial_lookup.emit(c, c.allocate((n-1).bit_length()), n, p)
        young = c.gate_counts
    else:
        tape = cordic(2*s, p, True)
        young = dict(cx=tape.cx, ccx=tape.ccx)
    branch = cordic(u, p)
    # The preparation has p+1 nonzero controlled words besides bit zero
    # at these parameters. Each emits two CNOTs and has a matching adjoint.
    cx = 4*(p+1)
    assert gradient_counts(p, eps)[1] == cx
    ccx = kicks = words = 0
    for m in range(2, n+1):
        k = 1 << (isqrt(2*m-1)+1).bit_length()
        d = 1 << m.bit_length()
        columns = 2*isqrt(m-1)+3
        for _ in range(columns):
            for _ in range(m-1):
                cx += 2*young["cx"]
                ccx += 2*young["ccx"]
            kicks += m-1+k-1+d
        words += k-1
        cx += 2*(k-1)*branch.cx
        ccx += 2*(k-1)*branch.ccx
    assert (result.kickbacks, result.branch_words) == (kicks, words)
    assert result.cx == cx + kicks*(6*(p+2)+2)
    assert result.ccx == ccx + kicks*(2*(p+2)+2*(p+1))


def test_gradient_omits_small_rotations_and_counts_inverse():
    # Skip starting at j=12, since 2/2^12 <= 1/(2*32*22).
    assert gradient_counts(20, Fraction(1, 2))[1] == 4*11
