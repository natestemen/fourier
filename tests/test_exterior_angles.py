"""Check the complete reversible probability loader on runtime bit strings."""

from itertools import product
from math import acos, pi, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_angles import rotate_probability, xor_probability_angle  # noqa: E402
from finite_gate_lowering import FINITE_OPS, lower_circuit, ry_matrix  # noqa: E402
from reversible_gate_ir import BooleanBuilder, Circuit, basis_index  # noqa: E402


def _packed_angle_test(width_a, width_b, bits, pairs):
    circuit = Circuit()
    a, d, out = (circuit.allocate(w) for w in (width_a, width_b, bits+1))
    report = xor_probability_angle(circuit, a, d, out)
    assert set(circuit.gate_counts) <= {"x", "cx", "ccx"}
    assert report.gate_count == len(circuit.gates)
    # Pack many complete basis states into the bits of each wire. Include
    # dirty external XOR answers. All temporary wires must return to zero.
    data = [0]*circuit.qubit_count
    mask = (1 << len(pairs))-1
    for lane, (u, v) in enumerate(pairs):
        for word, value in ((a, u), (d, v), (out, lane)):
            for j, wire in enumerate(word):
                data[wire.index] |= ((value >> j) & 1) << lane
    original = data.copy()
    for gate in circuit.gates:
        flip = mask
        for index in gate.wires[:-1]:
            flip &= data[index]
        data[gate.wires[-1]] ^= flip
    assert data[:len(a)+len(d)] == original[:len(a)+len(d)]
    assert not any(data[len(a)+len(d)+len(out):])
    worst = 0.
    for lane, (u, v) in enumerate(pairs):
        index = sum((((data[t.index] ^ original[t.index]) >> lane) & 1) << i
                    for i, t in enumerate(out))
        assert 0 <= index <= 1 << bits
        if u >= v:
            assert index == 0
        elif u == 0:
            assert index == (1 << bits)
        elif 2*u == v:
            assert index == (1 << (bits-1))
        phi = acos(sqrt(u/v)) if u < v else 0.
        worst = max(worst, abs(phi-index*pi/(2 << bits)))
    assert worst < report.arithmetic_error
    return report, worst


@pytest.mark.parametrize("bits", [1, 4, 8, 12])
def test_all_six_bit_ratios_and_dirty_targets(bits):
    _packed_angle_test(6, 6, bits, list(product(range(64), repeat=2)))


def test_unequal_widths_extreme_ratios_and_quadratic_budget():
    rng = Random(4260)
    for w, v, bits in [(4, 21, 8), (21, 6, 12), (28, 28, 16)]:
        n = min(w, v)
        pairs = [(1, 2**v-1), (2**n-2, 2**n-1), (1, 1), (0, 0)]
        pairs += [(rng.randrange(2**w), rng.randrange(2**v)) for _ in range(64)]
        report, _ = _packed_angle_test(w, v, bits, pairs)
        assert report.gate_count < 160*(max(w, v)+bits)**2


def test_clifford_t_loader_coherent_control_amplitude_phase_and_inverse():
    c = Circuit()
    a, d = c.allocate(3), c.allocate(3)
    ctrl, target = c.allocate(2)
    report = rotate_probability(c, a, d, target, bits=5, control=ctrl)
    plan = lower_circuit(c, tolerance=0.002, basis_depth=14, max_recursion_degree=4)
    assert set(plan.gate_counts) <= FINITE_OPS
    assert plan.elementary_gate_count > report.gate_count
    assert plan.gate_counts["t"]+plan.gate_counts["tdg"] >= 7*c.gate_counts["ccx"]
    initial, ideal = {}, {}
    cases = [(1, 3, 1), (2, 3, 1), (1, 2, 1), (0, 2, 1),
             (3, 1, 1), (1, 0, 1), (4, 5, 0)]
    for i, (u, v, active) in enumerate(cases):
        pos = basis_index(((a, u), (d, v), ((ctrl,), active)))
        incoming = np.array([1., 1j])*(1j**i/sqrt(2*len(cases)))
        angle = 2*acos(sqrt(u/v)) if active and u < v else 0.
        outgoing = ry_matrix(angle) @ incoming
        for j in range(2):
            key = pos | j << target.index
            initial[key] = incoming[j]
            ideal[key] = outgoing[j]
    result = plan.simulate(initial)
    # Any remaining gate-IR work bit would produce an unexpected key.
    assert result.keys() <= ideal.keys()
    gap = sqrt(sum(abs(ideal[k]-result.get(k, 0))**2 for k in ideal))
    assert gap <= report.arithmetic_error+plan.operator_error_bound
    inverse = lower_circuit(c.inverse(), tolerance=0.002, basis_depth=14,
                            max_recursion_degree=4)
    recovered = inverse.simulate(result)
    assert recovered.keys() <= initial.keys()
    assert max(abs(recovered.get(k, 0)-t) for k, t in initial.items()) < 1e-10


def test_structural_endpoints_and_rejected_aliases():
    c = Circuit()
    den, target = c.allocate(2), c.allocate(1)[0]
    assert rotate_probability(c, den, den, target).gate_count == 0
    assert rotate_probability(c, (0,), den, target, control=0).gate_count == 0
    with pytest.raises(ValueError, match="separate"):
        rotate_probability(c, den, (1,), den[-1])
    with pytest.raises(ValueError, match="distinct"):
        xor_probability_angle(c, den, (1,), den)
    with pytest.raises(ValueError, match="positive"):
        rotate_probability(c, den, (1,), target, bits=0)
    with pytest.raises(ValueError, match="nonempty"):
        rotate_probability(c, (), den, target)
    const = BooleanBuilder.const
    rotate_probability(c, const(0, 1), const(4, 3), target)
    assert c.gate_counts == {"ry": 1}
    assert c.gates[0].angle == pi
