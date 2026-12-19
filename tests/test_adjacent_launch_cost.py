"""Check the launch subtotal and literal predecessor circuits."""
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from adjacent_boxes import Window, plan, precision, prefix
from adjacent_launch_cost import boundary_cost, launch_cell_cost, launch_grid_cost
from reversible_join_probe import bitonic_comparators
from shared_lookup_cost import ReadCircuit, _merge, cell_histogram, rank_grid_cost


class _BoundaryTape(ReadCircuit):
    """Small literal implementation. Record.query holds is_table here."""

    def __init__(self, k, d, u, n, method):
        self.gates, self.width = [], 0
        f = k.bit_length()
        self.length = self._alloc(f)
        self.inputs = [(self._alloc(d), self._alloc(2*u+d)) for _ in range(k)]
        self.keys = [self._alloc(d+1) for _ in range(n)]
        a, q = 1 << (k-1).bit_length(), 1 << (n-1).bit_length()
        self.records = [self._row(d+1, f+2*u+d) for _ in range(a+q)]
        live = []
        for i, (x, payload) in enumerate(self.inputs):
            index = self._alloc(f)
            for j, z in enumerate(index):
                if i >> j & 1:
                    self._emit(z)
            live.append(self._compare(self.length, index))
            if method == "merge":
                row = self.records[i]
                self._emit(row.inactive, live[i])
                for bit, z in zip(x, row.key):
                    self._emit(z, live[i], bit)
                for j, z in enumerate(row.data[:f]):
                    if (i+1) >> j & 1:
                        self._emit(z)
                for bit, z in zip(payload, row.data[f:], strict=True):
                    self._emit(z, bit)
        self.answers = [rec.data for rec in self.records[a:a+n]]
        if method == "scan":
            for key, word in zip(self.keys, self.answers, strict=True):
                masks = self._alloc(k+1)
                for i, (x, _) in enumerate(self.inputs):
                    less = self._compare(key, x+self._alloc(1))
                    self._emit(masks[i], less, live[i])
                for i, (_, payload) in enumerate(self.inputs):
                    flag, = self._alloc(1)
                    self._emit(flag, masks[i])
                    self._emit(flag, masks[i+1])
                    for j, z in enumerate(word[:f]):
                        if (i+1) >> j & 1:
                            self._emit(z, flag)
                    for bit, z in zip(payload, word[f:], strict=True):
                        self._emit(z, flag, bit)
            return
        for row in self.records[:a]:
            self._emit(row.inactive)
            self._emit(row.query)
        for key, row in zip(self.keys, self.records[a:]):
            for bit, z in zip(key, row.key, strict=True):
                self._emit(z, bit)
        for row in self.records[a+n:]:
            self._emit(row.inactive)
        switches = []
        for i, j, asc in bitonic_comparators(q):
            left, right = self.records[a+i], self.records[a+j]
            if not asc:
                left, right = right, left
            x, y = left.sort_key[1:], right.sort_key[1:]
            swap = self._compare(x, y)
            self._swap(swap, x, y)
            switches.append((swap, left.data, right.data))
        for i, j in _merge(tuple(range(a)), tuple(range(a, a+q))):
            left, right = self.records[i], self.records[j]
            swap = self._compare(left.sort_key, right.sort_key)
            self._swap(swap, left.wires, right.wires)
            switches.append((swap, left.data, right.data))
        for prev, cur in zip(self.records, self.records[1:]):
            self._emit(cur.query)
            for x, y in zip(prev.data, cur.data, strict=True):
                self._emit(y, cur.query, x)
            self._emit(cur.query)
        for swap, x, y in reversed(switches):
            self._swap(swap, x, y)


@pytest.mark.parametrize("k,n", [(1, 1), (1, 9), (3, 6), (7, 2), (16, 15)])
def test_predecessor_cost_erasure_and_aliases(k, n):
    d, u, f = 4, 5, k.bit_length()
    totals = []
    for method in ("merge", "scan"):
        tape = _BoundaryTape(k, d, u, n, method)
        assert all(len(g) == len(set(g)) for g in tape.gates)
        count = 2*sum(15 if len(g) == 3 else 1 for g in tape.gates)
        totals.append(boundary_cost(k, d, u, n, method=method))
        assert count <= totals[-1]
        rng = Random(k*n)
        data, want = [0]*tape.width, [0]*tape.width

        def put(reg, value, into):
            for i, wire in enumerate(reg):
                into[wire] |= ((value >> i) & 1) << lane

        for lane in range(100):
            size = lane % (k+1)
            put(tape.length, size, data)
            xs = sorted(rng.sample(range(1 << d), size))
            values = [rng.randrange(1 << (2*u+d)) for _ in range(k)]
            for i, (x, payload) in enumerate(tape.inputs):
                put(x, xs[i] if i < size else rng.randrange(1 << d), data)
                put(payload, values[i], data)
            for j, (key, word) in enumerate(zip(tape.keys, tape.answers, strict=True)):
                stop = (0, 16, 7, 7, rng.randrange(17))[(lane+j) % 5]
                rank = bisect_left(xs, stop)
                put(key, stop, data)
                put(word, (values[rank-1] << f) + rank if rank else 0, want)
        mask = (1 << 100)-1
        out = tape.simulate(data, mask)
        assert all(out[i] == want[i] for word in tape.answers for i in word)
        for gate in reversed(tape.gates):
            value = mask
            for bit in gate[1:]:
                value &= out[bit]
            out[gate[0]] ^= value
        assert out == data
    assert min(totals) == boundary_cost(k, d, u, n)


def test_one_anchor_cumulative_and_modular_scratch():
    rng = Random(104)
    d, k = 8, 100
    pr = precision(k, d, Fraction(1, 10**6))
    modulus = 1 << pr.weighted_bits
    data = prefix(sorted(rng.sample(range(1 << d), k)),
                  [rng.randrange(1, 1 << (pr.mass_bits+2*d)) for _ in range(k)])
    for level in range(d):
        width = 1 << level
        for side in (-1, 1):
            window = Window(128, width, side)
            ranks = lo, mid, hi = window.boundaries(data)
            first = window.cumulative(data, ranks, mid)
            full = window.cumulative(data, ranks, hi)
            for t in range(1 << (k-1).bit_length()):
                start = lo if t < mid else mid
                mass = data.weight[min(k, t)]-data.weight[start]
                moment = data.moment[min(k, t)]-data.moment[start]
                dist = side*(2*moment+mass-2*window.face*mass) % modulus
                a, c = (100, 64) if (t < mid) == (side == 1) else (57, 21)
                value = (a*width*mass-c*dist+(first if t >= mid else 0)) % modulus
                value = 0 if t <= lo else full if t >= hi else value
                assert value == window.cumulative(data, ranks, t) < modulus


def test_grid_charges_all_launches_and_copies():
    n, chunks, b = 1000000, 25, 80
    k, d = 1414, 21
    cfg = plan(k, d)
    hist = cell_histogram(n, chunks)
    grid = launch_grid_cost(n, chunks, b)
    assert grid.total == sum(launch_cell_cost(k, d, p, b).total*c for p, c in hist.items())
    assert grid.sources == 2*grid.targets
    v = 2*(b+4*d+k.bit_length()+1)+d
    copies = 2*v*((1 << cfg.rank_bits)-1)*sum(hist.values())*(4*cfg.rounds+2)
    assert grid.pivots == rank_grid_cost(n, chunks, v, cfg.rounds).total+copies
    assert grid.boundaries == 3*(2*cfg.rounds+1)*sum(
        c*boundary_cost(k, d, (v-d)//2, 3*p) for p, c in hist.items())
    assert launch_cell_cost(1, 1, 1, 10).pivots == 0
    for bad in [0, -1, 1.5]:
        with pytest.raises(ValueError):
            launch_cell_cost(3, 3, bad, 10)
        with pytest.raises(ValueError):
            boundary_cost(3, 3, 20, bad)
