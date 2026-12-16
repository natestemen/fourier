"""Gate-level antisymmetry, including variable degree, sign and released tape."""

from itertools import combinations, permutations
from math import atan, factorial, pi, sqrt
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_wedge import _angle, antisymmetrize  # noqa: E402
from finite_gate_lowering import FINITE_OPS, lower_circuit  # noqa: E402
from reversible_gate_ir import Circuit, basis_index  # noqa: E402


def _program(capacity, width, bits=12):
    c = Circuit()
    degree = c.allocate(max(1, capacity.bit_length()))
    slots = tuple(c.allocate(width) for _ in range(capacity))
    guard, = c.allocate(1)
    logical = c.qubit_count
    report = antisymmetrize(c, slots, degree, bits=bits)
    assert report.gate_count == len(c.gates)
    assert set(c.gate_counts) <= {"x", "cx", "ccx", "ry", "cry", "z"}
    assert c._free == set(range(logical, c.qubit_count))

    def encode(values):
        # A live guard and an active zero coordinate catch accidental
        # aliasing or use of 0 as a sentinel in a label word.
        return basis_index([(degree, len(values)), ((guard,), 1), *zip(slots, values)])
    return c, report, encode


def _expected(encode, labels):
    return {encode(p): (-1)**sum(a > b for j, b in enumerate(p) for a in p[:j])
            / sqrt(factorial(len(p))) for p in permutations(labels)}


def _gap(a, b):
    return sqrt(sum(abs(a.get(x, 0)-b.get(x, 0))**2 for x in a.keys() | b.keys()))


@pytest.mark.parametrize("k", range(6))
def test_all_degrees_and_zero_work(k):
    c, report, encode = _program(k, 3)
    for v in range(k+1):
        labels = (0, 1, 3, 5, 7)[:v]
        expected = _expected(encode, labels)
        actual = c.simulate({encode(labels): 1.})
        assert actual.keys() == expected.keys()
        assert _gap(actual, expected) < report.rounding_error_bound + 1e-12


def test_entangled_degrees_and_adjoint_on_nonideal_input():
    c, report, encode = _program(3, 2)
    initial, expected = {}, {}
    for v in range(4):
        for labels in combinations(range(4), v):
            phase = (1j)**len(initial)/sqrt(15)
            initial[encode(labels)] = phase
            expected.update((i, x*phase) for i, x in _expected(encode, labels).items())
    out = c.simulate(initial)
    assert out.keys() == expected.keys()
    assert _gap(out, expected) <= report.rounding_error_bound + 1e-12
    assert _gap(c.inverse().simulate(out), initial) < 2e-13
    assert _gap(c.inverse().simulate(expected), initial) <= report.rounding_error_bound + 1e-12
    # Outside the promise, the full physical extension is still unitary.
    dirty = {encode((2, 2, 0)): 1.}
    assert _gap(c.simulate(c.inverse().simulate(dirty)), dirty) < 2e-13


@pytest.mark.parametrize("k", [2, 3])
def test_actual_finite_rotations_and_work(k):
    c, report, encode = _program(k, 2)
    plan = lower_circuit(c, tolerance=1e-5, max_recursion_degree=5)
    assert set(plan.gate_counts) <= FINITE_OPS
    labels = tuple(range(k))
    initial = {encode(labels): 1.}
    expected = _expected(encode, labels)
    actual = plan.simulate(initial)
    assert actual.keys() == expected.keys()
    assert _gap(actual, expected) < report.rounding_error_bound + plan.operator_error_bound + 1e-10
    # Include every Clifford+T op in a second simulation, with no
    # arithmetic acceleration and a bound on intentionally discarded norm.
    stats = {}
    literal = plan.materialize().simulate(initial, cutoff=1e-13, stats=stats)
    assert stats["discarded_norm_bound"] < 1e-8
    assert _gap(literal, actual) < stats["discarded_norm_bound"] + 1e-10


def test_public_angle_rounding_and_power_of_two_shortcuts():
    for bits in [2, 8, 17, 32, 48]:
        for d in (1, 2, 9, 24):
            left = 1 << d
            assert _angle(left, left, bits) == pi/2
            for right in (1, left//2, left-1):
                assert abs(_angle(left, right, bits)-2*atan(sqrt(right/left))) <= 2**(-bits)


def test_static_degrees_and_invalid_registers():
    c = Circuit()
    slots = tuple(c.allocate(2) for _ in range(3))
    label = basis_index([(slots[1], 2)])
    antisymmetrize(c, slots, 2)
    expected = {label: 1/sqrt(2), basis_index([(slots[0], 2)]): -1/sqrt(2)}
    assert _gap(c.simulate({label: 1.}), expected) < 1e-12
    with pytest.raises(ValueError, match="disjoint"):
        antisymmetrize(c, slots, slots[0])
    with pytest.raises(ValueError, match="narrow"):
        antisymmetrize(c, slots, (0,))
    with pytest.raises(ValueError, match="capacity"):
        antisymmetrize(c, slots, 4)
    with pytest.raises(ValueError, match="angle bits"):
        antisymmetrize(c, slots, 2, bits=49)
