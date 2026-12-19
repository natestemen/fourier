"""Gate-by-gate verification of shared reads and their literal reversals."""
from collections import Counter
from itertools import product
from math import isqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_lookup import Lookup
from finite_gate_lowering import CCX_WORD
from shared_lookup_cost import (
    GateCount, ReadCircuit, cell_histogram, fixed_read_cost, grid_cost, rank_grid_cost, read_cost,
)
from slab_crossover import compare


def _count(gates):
    histogram = Counter(len(g) for g in gates)
    assert all(len(g) == len(set(g)) for g in gates)
    return GateCount(histogram[1], histogram[2], histogram[3])


def _verify(tape, cases, fixed):
    # Pack independent inputs, so all scratch wires can be compared as well.
    data = [0]*tape.width
    wanted = [[0]*len(word) for word in tape.answers]
    size = 0
    for bit, (table, queries) in enumerate(cases):
        lane = 1 << bit
        size += 1
        values = {key: v for key, v, off in table if not off}
        for records, rows in ((tape.table, table), (tape.queries, queries)):
            for rec, (key, v, off) in zip(records, rows, strict=True):
                if not fixed or not rec.data:
                    for i, w in enumerate(rec.key):
                        data[w] |= (key >> i & 1) << bit
                data[rec.inactive] |= lane if off else 0
                for i, w in enumerate(rec.data):
                    data[w] |= (v >> i & 1) << bit
        for word, (key, _, off) in zip(wanted, queries, strict=True):
            value = 0 if off else values.get(key, 0)
            for i in range(len(word)):
                word[i] |= (value >> i & 1) << bit
    mask = (1 << size)-1
    out = tape.simulate(data, mask)
    assert [[out[k] for k in reg] for reg in tape.answers] == wanted
    for g in reversed(tape.gates):
        toggle = mask
        for ctl in g[1:]:
            toggle &= out[ctl]
        out[g[0]] ^= toggle
    assert out == data
    return size


@pytest.mark.parametrize("method", ["merge", "scan"])
def test_exhaustive_misses_duplicates_and_inactive_tail(method):
    tape = ReadCircuit(2, 2, 1, 1, method)
    records = tuple(product(range(2), repeat=3))
    queries = tuple(product(range(2), [0], range(2)))
    valid = [(a, b) for a in records for b in records
             if a[2] <= b[2] and (b[2] or a[0] < b[0])]
    assert _verify(tape, product(valid, product(queries, repeat=2)), False) == 576
    assert 2*_count(tape.gates) == read_cost(2, 2, 1, 1, method=method)


@pytest.mark.parametrize('t,q', [(1, 1), (1, 7), (7, 1), (3, 15), (16, 2), (17, 25), (5, 3)])
def test_literal_costs_and_variable_lengths(t, q):
    rng = Random(91+t+q)
    cases = []
    for _ in range(50):
        active = rng.randrange(t+1)
        keys = sorted(rng.sample(range(32), active))
        table = [(key, rng.randrange(16), 0) for key in keys]
        table.extend((rng.randrange(32), rng.randrange(16), 1) for _ in range(t-active))
        queries = [(rng.randrange(32), 0, rng.randrange(2)) for _ in range(q)]
        cases.append((table, queries))
        if keys:
            cases.append((table, [(keys[-1], 0, 0)]*q))
    for method in ['merge', 'scan']:
        tape = ReadCircuit(t, q, 5, 4, method)
        _verify(tape, cases, False)
        assert 2*_count(tape.gates) == read_cost(t, q, 5, 4, method=method)
    assert 2*_count(Lookup(t, q, 5, 4).gates) == read_cost(t, q, 5, 4, method='audit')
    assert read_cost(t, q, 5, 4).total == min(
        read_cost(t, q, 5, 4, method=m).total for m in ("merge", "scan"))


@pytest.mark.parametrize("method", ["unary", "merge"])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16, 64])
def test_fixed_rank_queries(method, rows):
    rng = Random(91+rows)
    for q in [1, 4, 11]:
        tape = ReadCircuit(rows, q, rows.bit_length()-1, 7, "fixed_"+method)
        def cases():
            for _ in range(70):
                table = [(i, rng.randrange(128), 0) for i in range(rows)]
                yield table, [(rng.randrange(rows), 0, 0) for _ in range(q)]
                yield table, [(rows-1, 0, 0)]*q
        _verify(tape, cases(), True)
        assert 2*_count(tape.gates) == fixed_read_cost(rows, q, 7, method=method)


def test_exact_and_relative_phase_word_lengths():
    assert len(CCX_WORD) == 15
    assert sum(x.op in ('t', 'tdg') for x in CCX_WORD) == 7
    # Verify the phase-relaxed 9-gate CCX used only in compute-use-adjoint.
    # Local bits are first control, second control, target.
    op = np.eye(8, dtype=complex)
    h = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
    t = np.diag([1., np.exp(1j*np.pi/4)])
    for gate in [h, t, 1, t.conj(), 0, t, 1, t.conj(), h]:
        if type(gate) is int:
            op = op[[i ^ (4 if i & (1 << gate) else 0) for i in range(8)]]
        else:
            op = np.kron(gate, np.eye(4)) @ op
    np.testing.assert_allclose(abs(op), np.eye(8)[[0, 1, 2, 7, 4, 5, 6, 3]], atol=1e-14)
    assert GateCount(1, 2, 3).total == 48
    assert GateCount(1, 2, 3).relative_total == 30
    assert GateCount(1, 2, 3).t_count == 21
    assert GateCount(1, 2, 3).relative_t_count == 12


@pytest.mark.parametrize("n,m", [(10, 3), (100, 9), (512, 2), (250000, 13), (1000000, 25)])
def test_histogram_and_lookup_aggregate(n, m):
    g = compare(n, m)
    hist = cell_histogram(n, m)
    assert sum(hist.values()) == g.cells
    assert sum(k*c for k, c in hist.items()) == g.particles
    d, k = (2*n).bit_length(), 1+(isqrt(1+8*n)-1)//2
    a = grid_cost(n, m, 63, 37)
    b = grid_cost(n, m, 63, 37, descriptors=False)
    assert a.total > b.total
    expected = sum((4*37+2)*count*read_cost(min(k, 2**j), q, max(1,j), 63).total
                   for q, count in hist.items() for j in range(d))
    assert b.total == expected
    expected = sum((4*37+2)*count*fixed_read_cost(2**j, q, 160).total
                   for q, count in hist.items() for j in range((k-1).bit_length()))
    assert rank_grid_cost(n, m, 160, 37).total == expected


def test_invalid_inputs():
    for args in [(0, 1, 1), (3, 1, 4), (8, -1, 1), (4, 1, 1.5)]:
        with pytest.raises(ValueError):
            fixed_read_cost(*args)
    with pytest.raises(ValueError):
        read_cost(1, 2, 3, 4, method='invalid')
    with pytest.raises(ValueError):
        cell_histogram(77, 1)
