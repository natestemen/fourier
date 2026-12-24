"""Gate-by-gate reversible lookup tests, including nonzero targets and misses."""
from itertools import product
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_lookup import Lookup  # noqa: E402


def verify(circuit, cases):
    words = [0]*circuit.width
    expected = [0]*circuit.width
    lanes = 0
    for table, requests in cases:
        lookup = {k: v for k, v, inactive in table if not inactive}
        lane = 1 << lanes
        lanes += 1
        for records, slots, query in ((table, circuit.table, False),
                                      (requests, circuit.queries, True)):
            for (key, data, inactive), rec in zip(records, slots, strict=True):
                value = data ^ (lookup.get(key, 0) if query and not inactive else 0)
                for j, i in enumerate(rec.key):
                    if key >> j & 1:
                        words[i] |= lane
                        expected[i] |= lane
                for j, i in enumerate(rec.data):
                    if data >> j & 1:
                        words[i] |= lane
                    if value >> j & 1:
                        expected[i] |= lane
                if inactive:
                    words[rec.inactive] |= lane
                    expected[rec.inactive] |= lane
    assert lanes
    assert all(1 <= len(g) <= 3 and len(set(g)) == len(g) for g in circuit.gates)
    assert circuit.simulate(words, (1 << lanes)-1) == expected  # all tape also zero
    assert circuit.simulate(expected, (1 << lanes)-1) == words
    return lanes


def test_exhaustive_coherent_addresses_and_clean_work():
    # All 1-bit queries, answers, activity bits, and valid 2-record tables.
    rows = list(product(range(2), repeat=3))
    tables = [(x, y) for x, y in product(rows, repeat=2)
              if x[0] != y[0] or x[2] or y[2]]
    assert verify(Lookup(2, 2, 1, 1), product(tables, product(rows, repeat=2))) == 3584


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("hit", [0, 1])
def test_shared_lookup_inside_individual_reflections(degree, hit):
    """Two slots, each (source, prefix, flag). Only source zero is valid."""
    circuit = Lookup(1, 2, 2, 1)
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    identity = np.eye(2)
    prefix = np.kron(np.kron(identity, hadamard), identity)
    joint = np.zeros((64, 64))
    # The shared table is {(source=0, prefix=hit): 1}. Form the entire
    # operator on signals, including invalid sources and nonzero flags.
    for keys in product(range(4), repeat=2):
        wires = [0] * circuit.width
        row, = circuit.table
        wires[row.key[0]] = hit
        wires[row.data[0]] = 1
        for i, query in enumerate(circuit.queries):
            wires[query.key[0]] = keys[i] & 1
            wires[query.key[1]] = keys[i] >> 1
            wires[query.inactive] = int(i >= degree)
        read = circuit.simulate(wires)
        rotations = [hadamard if read[q.data[0]] else identity for q in circuit.queries]
        # The flag rotations leave both address and answer wires intact.
        indices = [8*(2*keys[0]+a) + 2*keys[1]+b for a, b in product(range(2), repeat=2)]
        joint[np.ix_(indices, indices)] = np.kron(*rotations)
        assert circuit.simulate(read) == wires

    def active_product(local):
        return np.kron(*(local if i < degree else np.eye(8) for i in range(2)))

    launch = joint @ active_product(prefix)
    # Independently form the local unitary using direct addressing.
    flag = np.eye(8)
    block = slice(2*hit, 2*hit+2)
    flag[block, block] = hadamard
    local = flag @ prefix
    np.testing.assert_allclose(launch, active_product(local), atol=1e-14, rtol=0)
    # Conjugate the product of local tests. The reference needs just
    # the clean column of each local launch, never its other columns.
    clean = np.diag([1] + [-1]*7)
    reflection = 2*np.outer(local[:, 0], local[:, 0]) - np.eye(8)
    for sign in (1, -1):
        actual = launch @ active_product(sign*clean) @ launch.T
        np.testing.assert_allclose(actual, active_product(sign*reflection), atol=1e-14, rtol=0)


@pytest.mark.parametrize("t,q", [(0, 3), (2, 0), (1, 5), (5, 3), (7, 9), (11, 8)])
def test_unsorted_padded_tables_and_repeated_queries(t, q):
    rng = Random(41+t+q)
    def examples():
        for _ in range(80):
            rows = [(k, rng.randrange(128), rng.randrange(2)) for k in rng.sample(range(16), t)]
            requests = [(rng.randrange(16), rng.randrange(128), rng.randrange(2)) for i in range(q)]
            yield rows, requests
            if rows:
                yield rows, [(rows[0][0], rng.randrange(128), 0) for i in range(q)]
    verify(Lookup(t, q, 4, 7), examples())


def test_compiler_scales_with_aggregate_capacity():
    for k in range(1, 8):
        n = 2**k
        network = Lookup(n//2, n//2, k, k+1)
        assert len(network.gates) <= 64*n*(k+2)*(1+k*k)
        assert network.width <= 32*n*(k+2)*(1+k*k)


def test_aliasing_answer_wires_corrupts_a_table_row():
    c = Lookup(2, 2, 1, 1, unsafe_alias=True)
    data = [0]*c.width
    data[c.table[0].data[0]] = 1
    data[c.table[1].key[0]] = 1
    out = c.simulate(data)
    assert [out[r.data[0]] for r in c.table] == [1, 1]  # should be [1, 0]
    assert [out[r.data[0]] for r in c.queries] == [1, 0]  # should be [1, 1]
    verify(Lookup(2, 2, 1, 1), [([(0, 1, 0), (1, 0, 0)], [(0, 0, 0)]*2)])
