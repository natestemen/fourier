"""Compare bit-sliced execution to literal gate-IR sparse evolution."""

from math import pi
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_angles import rotate_probability  # noqa: E402
from exterior_trace import simulate  # noqa: E402
from finite_gate_lowering import lower_circuit  # noqa: E402
from reversible_gate_ir import Circuit, Gate, basis_index  # noqa: E402


def _compare(circuit, inputs, matrices=None):
    actual = simulate(iter(circuit.gates), circuit.qubit_count, iter(inputs), matrices)
    assert len(actual) == len(inputs)
    for column, j in zip(actual, inputs):
        expected = circuit.simulate({j: 1}, rotation_matrices=matrices)
        assert sum(abs(column.get(k, 0)-expected.get(k, 0))**2
                   for k in column.keys() | expected.keys())**.5 < 1.e-11


def test_dense_interference_late_controls_and_repeated_inputs():
    rng = Random(240)
    c = Circuit()
    w = c.allocate(6)
    for _ in range(100):
        a, b, t = rng.sample(w, 3)
        rng.choice([lambda: c.h(t), lambda: c.ry(pi/3, t), lambda: c.ry(-pi/8, t, a),
                    lambda: c.cx(a, t), lambda: c.ccx(a, b, t), lambda: c.z(t),
                    lambda: c.s(t), lambda: c.t(t), lambda: c.sdg(t),
                    lambda: c.tdg(t), lambda: c.x(t)])()
    c.global_phase(.18)
    _compare(c, [0, 5, 2, 5, 19, 42, 63])


def test_repeated_rotations_with_boolean_work_and_released_scratch():
    c = Circuit()
    a, d = c.allocate(3), c.allocate(3)
    ctrl, target = c.allocate(2)
    rotate_probability(c, a, d, target, bits=4, control=ctrl)
    plan = lower_circuit(c, tolerance=.002, basis_depth=14, max_recursion_degree=4)
    inputs = [basis_index(((a, u), (d, v), ((ctrl,), e), ((target,), t)))
              for u, v, e, t in ((1, 3, 1, 0), (3, 5, 1, 1), (0, 2, 1, 0),
                                  (2, 1, 1, 1), (2, 7, 0, 0))]
    _compare(c, inputs, plan.rotation_matrices)
    outputs = simulate(c.gates, c.qubit_count, inputs, plan.rotation_matrices)
    for column, j in zip(outputs, inputs):
        assert set(column) <= {j, j ^ (1 << target.index)}


def test_dirty_high_bit_is_part_of_pair_identity():
    n = 120_000
    h = Gate("h", (0,))
    cx = Gate("cx", (0, n-1))
    result, = simulate([h, cx, h], n, [0])
    high = 1 << (n-1)
    assert set(result) == {0, 1, high, high+1}
    assert result[high+1] == pytest.approx(-.5)
    assert result[0] == pytest.approx(.5)
    cleaned, = simulate([h, cx, h, h, cx, h], n, [0])
    assert set(cleaned) == {0}
    assert cleaned[0] == pytest.approx(1.)


def test_empty_input_and_invalid_basis():
    assert simulate((), 0, []) == []
    assert simulate((), 0, [0]) == [{0: 1}]
    with pytest.raises(ValueError, match="outside"):
        simulate((), 1, [2])
    with pytest.raises(ValueError, match="opcode"):
        simulate([Gate("bad", (0,))], 1, [0])
