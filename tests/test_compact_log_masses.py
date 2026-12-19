import pytest

from experiments.compact_log_masses import butterfly, butterfly_cost, compact_plan
from experiments.fast_log_masses import fast_plan
from experiments.reversible_gate_ir import Circuit, basis_index, word_value
from experiments.shared_lookup_cost import GateCount


@pytest.mark.parametrize("width", range(1, 6))
@pytest.mark.parametrize("negative", [True, False])
def test_in_place_butterfly_exact_price_phase_and_erasure(width, negative):
    c = Circuit()
    a, b = c.allocate(width), c.allocate(width)
    carry, lost = c.allocate(2)
    (u, v), dropped = butterfly(c, a, b, carry, lost, negative=negative)
    assert GateCount(**c.gate_counts) == butterfly_cost(width)
    assert len(set(u+v+(carry,dropped))) == c.qubit_count == 2*width+2
    back = c.inverse()
    for i in range(1 << width):
        for j in range(1 << width):
            start = basis_index([(a, i), (b, j)])
            end, phase = c.simulate_basis(start)
            y = -j if negative else j
            assert phase == 1
            assert word_value(end, u) == (i+y) % (1 << width)
            assert word_value(end, v) == (i-y) % (1 << width)
            assert word_value(end, (carry, dropped)) == 2*(j >> (width-1))
            assert back.simulate_basis(end) == (start, 1)


def test_compact_convolution_subtotals():
    raw = fast_plan(1250000, 1581, 22, 80)
    cfg = compact_plan(1250000, 1581, 22, 80)
    assert cfg.space < raw.space//50
    assert raw.table.total < cfg.table.total < 2*raw.table.total


@pytest.mark.parametrize("length,width", [(4, 7), (8, 7), (16, 8), (32, 12), (64, 13)])
def test_complete_signed_transform_gate_budget_and_clean_inverse(length, width):
    from random import Random
    from experiments.compact_log_masses import emit_convolution, fft_cost
    from experiments.fast_log_masses import _decompose, _log

    splits = list(_decompose(length))
    scale = 1 << sum(_log(2*m) for m, _ in splits)
    digits = 2+sum(_log(m) for m, _ in splits)
    c = Circuit()
    rng = Random(123)
    words = [c.allocate(digits) for _ in range(length)]
    kernel = [rng.randint(-(1 << width), 1 << width) for _ in words]
    out = emit_convolution(c, words, kernel, width)
    gates, space = fft_cost(length, digits, width)
    assert c.qubit_count == space
    assert len(set(t for word in out for t in word)) == length*width
    for op in ("x", "cx", "ccx"):
        assert c.gate_counts.get(op, 0) <= getattr(gates, op)
    assert c.gate_counts["ccx"] == gates.ccx
    # Parallel basis simulation of the full forward and backward tapes.
    cases = [[rng.randrange(-1, 2) for _ in words] for _ in range(37)]
    cases += [[1]*length, [-1]*length, [0]*length]
    lanes = [0]*space
    for index, source in enumerate(cases):
        for word, value in zip(words, source):
            for i, bit in enumerate(word):
                lanes[bit.index] |= ((value >> i) & 1) << index
    initial = lanes.copy()

    def apply(trace):
        for gate in trace:
            assert gate.op in ("x", "cx", "ccx")
            hit = (1 << len(cases))-1
            for control in gate.wires[:-1]:
                hit &= lanes[control]
            lanes[gate.wires[-1]] ^= hit

    apply(c.gates)
    for index, source in enumerate(cases):
        for j, output in enumerate(out):
            exact = sum(t*kernel[j-i]*(1 if i <= j else -1) for i, t in enumerate(source))
            measured = sum(((lanes[bit.index] >> index) & 1) << i for i, bit in enumerate(output))
            assert measured == (exact*scale) % (1 << width)
    apply(reversed(c.gates))
    assert lanes == initial
