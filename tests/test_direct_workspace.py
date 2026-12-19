"""Cross-check the direct workspace ledger against literal live wires."""

import pytest

from experiments import axial_lookup, normalized_masses as nm
from experiments.direct_clifford_cost import _blocks, kickback_ry
from experiments.direct_overhead import Pair, _factor
from experiments.direct_workspace import _factor_space, emit_factor, workspace
from experiments.normalized_angles import normalized_word
from experiments.reversible_gate_ir import (
    BooleanBuilder, Circuit, Wire, basis_index, inverse_gates, word_value,
)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("s,b", [(4, 2), (5, 7)])
def test_bounded_factor_wire_and_gate_counts(s, b, left):
    c = Circuit()
    value = c.allocate(b+1)
    corner, other, removable = [c.allocate(s) for _ in range(3)]
    flags = c.allocate(3)
    initial = c.qubit_count
    out = emit_factor(c, value, corner, other, removable, flags, left=left)
    assert c.qubit_count - initial == _factor_space(s, b)
    counts = c.gate_counts
    assert Pair(counts["cx"], counts["ccx"]) == _factor(s, b)
    undo = c.inverse()
    # Signed contents with both orders, zero-denominator guard and padding.
    sign = 1 if left else -1
    for activity, gap in [(7, 5), (7, 0), (6, 5), (5, 5), (3, 5)]:
        for x in (0, (1 << b)-1, 1 << b):
            src = basis_index([(value, x), (corner, -sign % (1 << s)),
                               (other, sign*(gap-1) % (1 << s)),
                               (removable, sign % (1 << s)), (flags, activity)])
            result, phase = c.simulate_basis(src)
            expected = 2*x//gap if activity == 7 and gap else x
            assert phase == 1 and word_value(result, out) == expected
            assert undo.simulate_basis(result) == (src, 1)


@pytest.mark.parametrize("tables", [True, False])
def test_simultaneous_reservations_at_axial_kickback(tables):
    # Literal retained arithmetic on a tiny layout. Charge record and
    # decision registers explicitly, omitting local control generation.
    n, s, p, b, t = 3, 4, 2, 3, 2
    k, u = 1 << t, b+1+t
    w = workspace(n, p, b, tables=tables)
    c = Circuit()
    data = c.allocate(5*n*s)
    gradient = c.allocate(p+2)
    records = 8

    def sorted_list():
        rows = [c.allocate(3*s+1) for _ in range(records)]
        for i in range(1, records.bit_length()):
            for _ in range(i):
                c.allocate(records//2)
        return [(row[:s], row[-1]) for row in rows]

    add, remove = sorted_list(), sorted_list()
    assert c.qubit_count == w.registers + w.gradient + w.corners
    weights = []
    start = c.qubit_count
    for i in range(k):
        x, live = add[i]
        value = c.allocate(b) + (live,)
        for j in range(k-1):
            y, valid = remove[j]
            z, other = add[j if j < i else j+1]
            value = emit_factor(c, value, x, z, y, (live, valid, other), left=j < i)
        weights.append(value)
    assert c.qubit_count - start == w.weight_tape

    start = c.qubit_count
    masses = [leaf+c.allocate(t) for leaf in weights]
    inputs = []
    while len(masses) > 1:
        next_level = []
        for a, d in zip(masses[::2], masses[1::2], strict=True):
            parent = nm._add(c, a, d)[0]
            next_level.append(parent)
            copies = c.allocate(2*u)
            for src, dst in zip(a+parent, copies, strict=True):
                c.cx(src, dst)
            inputs.append((copies[:u], copies[u:]))
        masses = next_level
    assert c.qubit_count - start == w.mass_tree
    start = c.qubit_count
    for a, d in inputs:
        normalized_word(BooleanBuilder(c), a, d, p)
    assert c.qubit_count - start == w.angle_tape

    c.allocate(s+t+1)
    # Stand-ins for the available control wires. Extra predicate work
    # belongs to the local allowance above the retained floor.
    gap, target, enable = data[:s], data[s], data[s+1]
    if tables:
        word = axial_lookup.emit(c, gap[:(n-1).bit_length()], n, p)
    else:
        duplicate = c.allocate(s)
        for a, d in zip(gap, duplicate, strict=True):
            c.cx(a, d)
        square = nm._multiply(c, gap, duplicate)
        word = normalized_word(BooleanBuilder(c), (1,), square, p)
    kickback_ry(c, word, target, enable, gradient)
    assert c.qubit_count == w.retained
    assert w.total == w.retained + w.local


def test_streamed_leaf_then_angle_reuse_and_cleanup():
    # Only the two streamed kernels run here. Reserve the rest of the banks
    # up front, with a fixed parent mass supplied to the angle computation.
    n, s, p, b, u = 3, 4, 2, 3, 6
    w = workspace(n, p, b, streamed=True)
    c = Circuit()
    x = [c.allocate(s) for _ in range(4)]
    y = [c.allocate(s) for _ in range(3)]
    live = c.allocate(7)
    low = c.allocate(b)
    leaf, parent, angle = c.allocate(u), c.allocate(u), c.allocate(p+1)
    c.allocate(w.registers + w.shared - c.qubit_count)
    base = c.qubit_count

    def leaf_word():
        value = low + (live[0],)
        for j in range(3):
            flags = live[0], live[j+1], live[j+4]
            value = emit_factor(c, value, x[0], x[j+1], y[j], flags, left=False)
        return value

    def angle_word():
        return normalized_word(BooleanBuilder(c), leaf, parent, p)

    for build, dest, size in [(leaf_word, leaf[:b+1], w.leaf_scratch),
                              (angle_word, angle, w.angle_scratch)]:
        start = len(c.gates)
        value = build()
        compute = c.gates[start:]
        # The tape is entirely fresh and no input wires are released.
        scratch = {i for gate in compute for i in gate.wires if i >= base}
        assert len(scratch) == size
        for src, dst in zip(value, dest, strict=True):
            c.cx(src, dst)
        c.append(inverse_gates(compute))
        c.release(Wire(i) for i in scratch)

    assert c.qubit_count == w.total
    data = [(live, 127), (parent, 8)]
    data += [(word, v % 16) for word, v in zip(x+y, [3, 1, -1, -3, 2, 0, -2], strict=True)]
    src = basis_index(data)
    result, phase = c.simulate_basis(src)
    assert phase == 1 and result >> base == 0
    assert word_value(result, leaf) == 2
    assert word_value(result, angle) == 3
    assert c.inverse().simulate_basis(result) == (src, 1)


@pytest.mark.parametrize("n", [2, 5, 16, 65, 129])
def test_streaming_reuses_leaf_angle_and_column_scratch(n):
    p, b = 7, 12
    w = workspace(n, p, b)
    streamed = workspace(n, p, b, streamed=True)
    _, _, _, k, _, _ = list(_blocks(n))[-1]
    assert streamed.weight_tape == k*(b+b+1)
    assert k*streamed.leaf_scratch + k*b == w.weight_tape
    assert streamed.angle_tape == (k-1)*(p+1)
    assert (k-1)*streamed.angle_scratch == w.angle_tape
    assert streamed.column == w.column
    assert streamed.total == streamed.registers + streamed.shared + max(
        streamed.leaf_scratch, streamed.angle_scratch, streamed.column)
    assert streamed.retained <= streamed.total < w.total
    assert streamed.total - streamed.retained <= streamed.local


def test_trivial_layout_and_validation():
    assert workspace(1, 1, 1).retained == workspace(1, 1, 1).total == 9
    for args in [(0, 1, 1), (2, 0, 1), (2, 1, True)]:
        with pytest.raises(ValueError):
            workspace(*args)
