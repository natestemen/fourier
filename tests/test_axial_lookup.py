"""Check public axial words and exact generator prices on both compilers."""
from random import Random

import pytest

from experiments.axial_lookup import angle, emit, generator, price, reprice
from experiments.direct_clifford_cost import direct_core, kickback_cost
from experiments.normalized_angles import normalized_word
from experiments.reversible_gate_ir import BooleanBuilder, Circuit, word_value
from experiments.shared_lookup_cost import GateCount


@pytest.mark.parametrize("bits", [6, 18, 64, 72])
def test_offline_indices_agree_with_normalized_root_cordic(bits):
    rng = Random(237)
    width = min(32, 2*bits)
    gaps = [0, 1, 2, 3, 5, 10, (1 << (width//2))-1]
    gaps.extend(rng.randrange(1 << (width//2)) for _ in range(6))
    b = BooleanBuilder(Circuit())
    for gap in gaps:
        ref = normalized_word(b, (1,), b.const(gap*gap, width), bits)
        assert angle(gap, bits) == sum(t << i for i, t in enumerate(ref))


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("v,b", [(2, 6), (7, 11), (35, 14), (125, 21), (1000, 68)])
def test_axial_price_matches_emission(v, b, relative):
    c = Circuit()
    dist = c.allocate((v-1).bit_length())
    word = emit(c, dist, v, b, relative=relative)
    reverse = c.inverse()
    for d in (0, 1, v//2, v-1):
        out, phase = c.simulate_basis(d)
        assert word_value(out, word) == angle(d, b)
        assert phase == 1 and reverse.simulate_basis(out) == (d, 1)
    g = 2*GateCount(**c.gate_counts)
    assert (g.relative_total if relative else g.total)+kickback_cost(b).total == price(v, b, relative)


def test_fallback_and_repricing_preserve_all_other_charges():
    n, s, p = 9999, 16, 68
    raw = direct_core(n, p, 112, s=s, normalize=True)
    fast = reprice(raw, s, tables=True)
    assert generator(n, s, p, tables=True).table
    assert not generator(n, s, p).table
    assert not generator(1, s, p, tables=True).table
    assert raw.generator_calls == fast.generator_calls
    assert fast.generator_rotation_gates == fast.generator_calls*price(n, p)
    assert fast.total-fast.generators == raw.total-raw.generators
    assert fast.total < raw.total//3
