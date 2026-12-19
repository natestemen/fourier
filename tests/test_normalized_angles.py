"""Check leading-pair normalization and the actual conditional gate price."""
from decimal import Decimal, localcontext
from itertools import product
from math import acos, pi, sqrt
from random import Random

import pytest

from experiments.direct_clifford_cost import kickback_ry, rotation_cost
from experiments.finite_gate_lowering import lower_circuit
from experiments.normalized_angles import (
    _guard, best_rotation, normalized_cost, normalized_word,
)
from experiments.reversible_gate_ir import BooleanBuilder, Circuit


@pytest.mark.parametrize("width,bits", [(1, 1), (5, 1), (6, 8), (7, 8), (18, 1)])
@pytest.mark.parametrize("unit", [False, True])
def test_actual_boolean_tapes_dirty_answers_and_endpoints(width, bits, unit):
    rng = Random(130)
    cases = (list(product(range(1 << width), repeat=2)) if width <= 7
             else [(0, 0), (0, 1), (1, 0), (1, 1), (1, 65535), (65534, 65535)]
             + [(rng.randrange(1 << width), rng.randrange(1 << width)) for _ in range(400)])
    if unit:
        cases = [(1, d) for d in sorted({v for a, v in cases})]
    c = Circuit()
    a, d, out = c.allocate(width), c.allocate(width), c.allocate(bits+1)
    b = BooleanBuilder(c)
    word = normalized_word(b, (1,) if unit else a, d, bits)
    b.copy_then_uncompute(word, out)
    lanes = [0]*c.qubit_count
    mask = (1 << len(cases))-1
    for j, (left, total) in enumerate(cases):
        for w, value in ((a, left), (d, total), (out, j)):
            for i, wire in enumerate(w):
                lanes[wire.index] |= ((value >> i) & 1) << j
    before = lanes.copy()
    for gate in c.gates:
        assert gate.op in ("x", "cx", "ccx")
        flip = mask
        for index in gate.wires[:-1]:
            flip &= lanes[index]
        lanes[gate.wires[-1]] ^= flip
    assert lanes[:2*width] == before[:2*width]
    assert not any(lanes[2*width+bits+1:])
    for j, (left, total) in enumerate(cases):
        index = sum((((lanes[t.index] ^ before[t.index]) >> j) & 1) << i
                    for i, t in enumerate(out))
        assert 0 <= index <= 1 << bits
        if left >= total:
            assert index == 0
        elif left == 0:
            assert index == 1 << bits
        else:
            expected = acos(sqrt(left/total))
            assert abs(index*pi/(2 << bits)-expected) < 1.5/(1 << bits)


@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("width,bits", [(5, 2), (12, 4), (18, 2)])
def test_literal_lowering_and_adjoint(width, bits, unit):
    c = Circuit()
    a, d = c.allocate(width), c.allocate(width)
    target, enable = c.allocate(2)
    gradient = c.allocate(bits+2)
    b = BooleanBuilder(c)
    word = normalized_word(b, (1,) if unit else a, d, bits)
    kickback_ry(c, word, target, enable, gradient)
    b.uncompute()
    plan = lower_circuit(c)
    exact = normalized_cost(width, bits, unit_numerator=unit)
    assert exact.total == plan.elementary_gate_count
    assert exact.t_count == plan.gate_counts["t"]+plan.gate_counts["tdg"]
    discounted = normalized_cost(width, bits, unit_numerator=unit, relative=True)
    pairs = sum(g.op == "ccx" for g in b.compute_gates)
    assert exact.total-discounted.total == 12*pairs
    assert exact.t_count-discounted.t_count == 6*pairs


def _rotation_column(index, bits):
    # Cosine and sine of pi*index/2^(bits+1) by independent half angles.
    x, y = Decimal(1), Decimal(0)
    c, s = Decimal(0), Decimal(1)
    for j in reversed(range(bits+1)):
        if (index >> j) & 1:
            x, y = x*c-y*s, x*s+y*c
        c, s = ((1+c)/2).sqrt(), ((1-c)/2).sqrt()
    return x, y


@pytest.mark.parametrize("width,bits,unit,expected", [(166, 80, False, 2021522),
                                                       (44, 84, True, 1659520)])
def test_full_precision_near_both_extremes(width, bits, unit, expected):
    cap = (1 << width)-1
    values = [(1, cap), (cap-1, cap), (cap//3, cap), (1, 2), (1, 3), (3, 11)]
    if unit:
        values = [(1, 1 << j) for j in (1, 2, 9, width-2, width-1)]+[(1, cap)]
    b = BooleanBuilder(Circuit())
    with localcontext() as ctx:
        ctx.prec = 110
        for a, d in values:
            word = normalized_word(b, (1,) if unit else b.const(a, width), b.const(d, width), bits)
            index = sum(t << i for i, t in enumerate(word))
            x, y = _rotation_column(index, bits)
            err = (x-(Decimal(a)/d).sqrt())**2 + (y-(Decimal(d-a)/d).sqrt())**2
            assert err.sqrt() < Decimal("1.5")/(1 << bits)
    selected = best_rotation(width, bits, unit_numerator=unit)
    assert selected.total == expected
    assert selected.total < rotation_cost(width, bits, unit_numerator=unit).total


def test_unsupported_width_and_nonwinning_normalization():
    bits = 1
    width = 2*(_guard(bits)+1)+1
    with pytest.raises(ValueError, match="too wide"):
        normalized_cost(width, bits)
    for w in (width, 1):
        assert best_rotation(w, bits) == rotation_cost(w, bits)
