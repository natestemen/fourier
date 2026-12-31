"""Exercise the emitted interface on valid inputs and all its work wires."""
import csv
from math import isqrt

from experiments import alternative_qft_probe as probe, qft_interface as interface
from experiments.reversible_gate_ir import Circuit, basis_index


def _edges(shape):
    x = tuple(sorted((shape[i-1] if i <= len(shape) else 0)+1-i
                     for i in probe.addable_rows(shape)))
    y = tuple(sorted(length-i for i, length in enumerate(shape, 1)
                     if i == len(shape) or length > shape[i]))
    return x, y


def _check(circuit, pairs):
    """Evaluate the whole X, CX, CCX circuit on bundled basis states."""
    def planes(indices):
        out = [0]*circuit.qubit_count
        for index, value in enumerate(indices):
            while value:
                out[(value & -value).bit_length()-1] |= 1 << index
                value &= value-1
        return out

    src, dst = zip(*pairs, strict=True)
    a = planes(src)
    for g in circuit.gates:
        assert g.op in ("ccx", "cx", "x")
        mask = (1 << len(src))-1
        for i in g.wires[:-1]:
            mask &= a[i]
        a[g.wires[-1]] ^= mask
    assert a == planes(dst)


def _all_updates_with_an_idle_sector(update, budget, workspace):
    n = 9
    k, w = (isqrt(8*n+1)+1)//2, (2*n).bit_length()
    c = Circuit()

    def array():
        return tuple((c.allocate(1)[0], c.allocate(w)) for _ in range(k))

    def encode(xy, shape):
        return basis_index(((flag, *word), 1+2*(val+n))
                           for slots, values in zip(xy, _edges(shape), strict=True)
                           for (flag, word), val in zip(slots, values))

    old, new = (array(), array()), (array(), array())
    box, enable = c.allocate(w), c.allocate(1)
    update(c, *old, box, enable[0], *new)
    pairs = []
    for a in range(n):
        for shape in probe.partitions(a):
            pairs.append((encode(old, shape), encode(new, shape)))
            for r in probe.addable_rows(shape):
                mu = probe.add_row(shape, r)
                fields = basis_index([(box, n+mu[r-1]-r), (enable, 1)])
                pairs.append((encode(old, shape) | fields, encode(new, mu) | fields))
    _check(c, pairs)
    _check(c.inverse(), [(b, a) for a, b in pairs])
    assert 2*n*c.gate_counts["ccx"] <= budget(n)
    assert c.qubit_count <= workspace*(k+4)*(w+1)


def test_all_updates_with_an_idle_sector():
    _all_updates_with_an_idle_sector(interface.update, lambda n: interface.costs(n)[0], 256)


def test_shift_update():
    from experiments import qft_corner_shift
    _all_updates_with_an_idle_sector(qft_corner_shift.update, qft_corner_shift.cost, 512)


def test_row_erasure_and_endpoint():
    v, w = 8, 5
    circuit = Circuit()
    old, rows, lengths = (tuple(circuit.allocate(w) for _ in range(v)) for _ in range(3))
    interface.convert(circuit, old, rows, lengths)
    pairs = []
    for a in range(v+1):
        for shape in probe.partitions(a):
            for word in probe.tableaux(shape):
                src = basis_index(zip(old, (v+c for c in probe.contents(word))))
                dst = basis_index([*zip(rows, word), *zip(lengths, shape)])
                pairs.append((src, dst))
    _check(circuit, pairs)
    _check(circuit.inverse(), [(b, a) for a, b in pairs])
    assert 2*circuit.gate_counts["ccx"] <= interface.costs(v)[1]


def test_budget_table():
    with (interface.DATA/"interface.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [{k: str(v) for k, v in r.items()} for r in interface.comparison()] == rows
    assert all(int(row["total_class"]) < int(row["rrz_class"]) for row in rows)
