"""Gate and word checks of the raw-node, fixed-point mass compiler."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, islice
from math import prod
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_compiler import Program  # noqa: E402
from exterior_masses import MassPlan, mass_plan, masses  # noqa: E402
from reversible_gate_ir import Circuit, basis_index  # noqa: E402


def _reference(x, y, k, star):
    def half(nodes, others, size):
        return tuple(Fraction(prod(abs(i-j) for j in others),
                              prod(abs(i-j) for j in nodes if j != i))
                     for i in nodes)+(0,)*(size-len(nodes))
    return half(x, y, k)+half(y, x, k-star)


def _packed_check(gates, width, cases):
    """Run every X/CX/CCX over parallel basis lanes. Test all work as well."""
    before = [0]*width
    after = [0]*width
    for lane, (a, b) in enumerate(cases):
        for index, bits in ((a, before), (b, after)):
            while index:
                low = index & -index
                bits[low.bit_length()-1] |= 1 << lane
                index ^= low
    mask = (1 << len(cases))-1
    counts = Counter()
    for gate in gates:
        assert gate.op in ("x", "cx", "ccx")
        assert len(set(gate.wires)) == len(gate.wires)
        counts[gate.op] += 1
        toggle = mask
        for i in gate.wires[:-1]:
            toggle &= before[i]
        before[gate.wires[-1]] ^= toggle
    assert before == after
    return dict(counts)


@pytest.mark.parametrize("star", [True, False])
@pytest.mark.parametrize("padded", [True, False])
def test_direct_xor_every_small_node_set_and_dirty_answers(star, padded):
    k, d, bits = 2, 3, 5
    width = 2*d+bits+1
    c = Circuit()
    nodes = [c.allocate(d) for _ in range(2*k-star)]
    targets = [c.allocate(width) for _ in nodes]
    active = c.allocate(k.bit_length()) if padded else None
    report = masses(c, nodes[:k], nodes[k:], targets[:k], targets[k:],
                    bits=bits, active=active)
    assert report.gate_count == len(c.gates)
    cases = []
    for m in range(k+1) if padded else (k,):
        for vals in combinations(range(1 << d), max(0, 2*m-star)):
            x, y = vals[1-star::2], vals[star::2]
            data = x+(0,)*(k-len(x))+y+(4,)*(k-star-len(y))
            mask = [j+5 for j in range(len(targets))]
            input_index = basis_index(list(zip(nodes, data))+list(zip(targets, mask))
                                      +([(active, m)] if padded else []))
            answer = [int(v * (1 << bits)) for v in _reference(x, y, k, star)]
            cases.append((input_index, input_index ^ basis_index(zip(targets, answer))))
    assert _packed_check(c.gates, c.qubit_count, cases) == c.gate_counts


@pytest.mark.parametrize("star", [True, False])
def test_scalable_program_matches_rational_masses_including_masked_coordinates(star):
    k = 6
    for d, bits in ((4, 6), (9, 13)):
        p = mass_plan(k, d, star=star, bits=bits, padded=True)
        # Adjacent points, empty boxes, dyadic seams and the maximum node.
        coords = sorted({0, 1, 2, 3, 4, 5, 7, 8, 9, 10, (1 << d)-3, (1 << d)-1})
        for active in (0, 1, 4, k):
            nodes = coords[len(coords)-max(0, 2*active-star):]
            x, y = nodes[1-star::2], nodes[star::2]
            actual = p.evaluate(x+[3]*(k-len(x)), y+[2]*(k-star-len(y)), active)
            exact = _reference(x, y, k, star)
            assert all(abs(a-(1 << bits)*e) < 1 for a, e in zip(actual, exact, strict=True))


def test_small_star_weight_needs_guard_bits():
    x, y = (0, 127, 255), (126, 128)
    expected = _reference(x, y, 3, True)
    assert expected[1] == Fraction(1, 16256)
    assert mass_plan(3, 8, star=True, bits=12).evaluate(x, y)[1] == 0
    for bits in (16, 30):
        values = mass_plan(3, 8, star=True, bits=bits).evaluate(x, y)
        for actual, exact in zip(values, expected, strict=True):
            assert actual > 0 and abs(actual-(1 << bits)*exact) < 1


def _tiny_program_cases():
    # Artificially undersized parameters exercise every operator template
    # while keeping a literal gate sweep small. This is a test of lowering,
    # not a numerical-accuracy guarantee for these deliberately tiny widths.
    plan = MassPlan(k=2, d=3, star=True, bits=1, padded=True, order=1, frac=4, width=10)
    cases = []
    for a, b, c in combinations(range(8), 3):
        for m in range(3):
            incoming = a | (c << 3) | (b << 6) | (m << 9) | (12345 << plan.input_width)
            result = plan.evaluate([a, c], [b], m)
            xor = sum(value << (plan.input_width+i*plan.output_width) for i, value in enumerate(result))
            cases.append((incoming, incoming ^ xor))
    return plan, cases


def test_gate_stream_and_tally_match_word_program_including_adjoint():
    plan, cases = _tiny_program_cases()
    assert _packed_check(plan.iter_gates(), plan.qubit_count, cases) == plan.gate_counts()


def test_exterior_dispatch_remaps_scratch_and_counts_both_mass_calls():
    plan, cases = _tiny_program_cases()
    # Isolate the two mass calls in the full scheduler. The intervening
    # core register models other live wires that the program must skip.
    blocks = {name: () for name in ("prefix", "wedge", "right", "left",
                                    "reflect_r", "reflect_l", "swap")}
    gap = 39
    program = Program(regs=None, blocks=blocks, work=plan.data_width+gap,
                      multipole=plan, rounds=1, bits=1, frac=1, network=True, wedge=None)
    assert program.qubit_count == plan.qubit_count+gap
    dirty = ((1 << gap)-1) << plan.data_width
    cases = [(a | dirty, b | dirty) for a, b in cases]
    counts = Counter(plan.gate_counts())
    assert _packed_check(program.ir("mass"), program.qubit_count, cases) == counts
    reverse = [(b, a) for a, b in cases]
    assert _packed_check(program.ir("-mass"), program.qubit_count, reverse) == counts
    lowered = program.lower()
    assert lowered.ir_count == 2*counts.total()
    assert lowered.gate_counts.total() == 2*(counts.total()+14*counts["ccx"])
    assert lowered.report()["t"] == 14*counts["ccx"]


def test_public_large_plan_can_stream_without_allocating_the_gate_trace():
    plan = mass_plan(5, 4, padded=True, bits=8)
    assert plan.output_width == 17
    prefix = list(islice(plan.iter_gates(), 512))
    assert len(prefix) == 512 and all(g.op in ("x", "cx", "ccx") for g in prefix)


def test_output_width_and_wire_alias_checks():
    c = Circuit()
    x, a = c.allocate(3), c.allocate(11)
    with pytest.raises(ValueError, match="mass wires"):
        masses(c, (x,), (), (a,), (), bits=5)
    with pytest.raises(ValueError, match="independent"):
        masses(c, (x,), (), (x+a,), (), bits=5)
