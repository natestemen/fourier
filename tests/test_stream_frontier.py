from itertools import combinations
from random import Random

import pytest

from experiments.open_cell_cost import toggles
from experiments.reversible_gate_ir import Circuit, basis_index
from experiments.shared_lookup_cost import GateCount
from experiments.slab_crossover import compare
from experiments.stream_frontier import (
    _difference, _dimensions, _window, address, dynamic_cost, move, pulled, stream_cost, turn,
    xor_difference,
)


def vertex_words(sites, k, d):
    return [t + (1 << d) for t in sorted(sites, reverse=True)] + [0]*(2*k-len(sites))


def edge_words(sites, k):
    return [t+1 for t in sorted(sites, reverse=True)] + [0]*(4*k-len(sites))


def _allocate(c, n, bits):
    return tuple(c.allocate(bits) for _ in range(n))


@pytest.mark.parametrize("d,k", [(2, 1), (4, 2), (5, 3)])
@pytest.mark.parametrize("vertex", [True, False])
def test_literal_symmetric_difference(d, k, vertex):
    c = Circuit()
    a = _allocate(c, 2*k, d+1)
    v, e = _allocate(c, 2*k, d+1), _allocate(c, 4*k, d)
    b, out = (e, v) if vertex else (v, e)
    before = c.qubit_count
    xor_difference(c, a, b, out, vertex=vertex)
    cost, work = _difference(k, d, vertex)
    assert GateCount(**c.gate_counts).total <= cost
    assert c.qubit_count-before <= work
    keys = range((1 << d)-1)
    rng = Random(3349)
    if k == 1:
        lists = [set(items) for length in range(3) for items in combinations(keys, length)]
    else:
        lists = [set(), {0}, {keys[-1]}] + [
            set(rng.sample(keys, rng.randint(0, 2*k))) for _ in range(5)]
    for x in lists:
        for y in lists:
            other = edge_words(x^y, k) if vertex else vertex_words(y, k, d)
            expected = vertex_words(y, k, d) if vertex else edge_words(x^y, k)
            start = basis_index(zip(a+b, vertex_words(x, k, d)+other, strict=True))
            # Nonzero target exercises XOR use for clearing.
            dirty = basis_index((z, rng.randrange(1 << len(z))) for z in out)
            end = start ^ dirty ^ basis_index(zip(out, expected, strict=True))
            assert c.simulate_basis(start ^ dirty) == (end, 1)


@pytest.mark.parametrize("size,k", [(1, 1), (3, 3), (4, 1), (7, 2), (13, 1), (19, 3)])
def test_quantum_window_dirty_neighbors_and_unaligned_writes(size, k):
    d = size.bit_length()+1
    c = Circuit()
    bank = _allocate(c, size, 2*d)
    edge = _allocate(c, 4*k, d)
    start, length = c.allocate(d), c.allocate(d)
    copied = _allocate(c, 4*k, d)
    initial = c.qubit_count
    # The first slot exists for all nonempty intervals. Clear it to
    # exercise writing through the reverse network.
    with pulled(c, bank, start, length, edge):
        for row, cache in zip(edge, copied):
            for x, y in zip(row, cache):
                c.cx(x, y)
        for row, cache in zip(edge[:2], copied):
            for x, y in zip(row, cache):
                c.cx(y, x)
    cost, work = _window(size, k, d)
    assert GateCount(**c.gate_counts).total - (4*k+2)*d <= cost
    assert c.qubit_count-initial <= work
    rng = Random(772)
    data = [rng.randrange(1 << (2*d)) for _ in bank]
    for s in range(size+1):
        for count in range(size-s+1):
            words = [(start, s), (length, count)]
            idx = basis_index(words + list(zip(bank, data)))
            result = data.copy()
            if count:
                result[s] = 0
            values = [z for x in data[s:s+min(count, 2*k)]
                      for z in (x % (1 << d), x >> d)]
            expected = basis_index(words + list(zip(bank, result)) + list(zip(copied, values)))
            assert c.simulate_basis(idx) == (expected, 1)


def test_boundary_placements_and_toggle_capacity():
    n = 12
    k, _ = _dimensions(n)
    def parts(remaining, limit):
        if not remaining:
            yield ()
        for x in range(1, min(limit, remaining)+1):
            for tail in parts(remaining-x, x):
                yield (x,)+tail
    for shape in parts(n, n):
        for horizontal in [False, True]:
            cursor = 0
            for j in range(n.bit_length()):
                r = 1 << j
                slots = min(r, n-r+1) if horizontal else n//r
                for index in range(slots):
                    start, length = address(shape, j, index, horizontal)
                    assert start == cursor
                    cursor += length
            assert cursor == n
        outer = set(toggles(shape, n))
        for h in range(1, shape[-1]+1):
            inner = shape[:-1]+((shape[-1]-h,) if h < shape[-1] else ())
            assert len(outer ^ set(toggles(inner, n))) <= min(4*k, 2*h)


def test_sweep_price_counts_moves_by_explicit_column_order():
    for n in range(2, 41):
        for m in range(2, min(n, 8)+1):
            w = (n+m-1)//m
            hs, vs = [], []
            for j in range(w.bit_length()):
                r = 1 << j
                hs.extend([j]*(m*min(r, w-r+1)))
                vs.extend([j]*(m*(w//r)))
            count = travels = 0
            hits = []
            for second in [False, True]:
                rows, cols = (hs, vs) if second else (vs, hs)
                rows = list(reversed(rows))
                pos = cells = 0
                for j, col in enumerate(cols):
                    for i, row in enumerate(rows):
                        if (row <= col) == second:
                            cells += 1
                            target = len(rows)-i+j
                            travels += abs(target-pos)
                            pos = target
                travels += len(rows)+len(cols)-pos
                hits.append(cells)
                count += cells
            c = stream_cost(n, m)
            assert c.runs == len(hs)+len(vs)
            assert c.moves == travels
            assert c.cells == count == compare(n, m).cells
            assert c.hits == max(hits)
            assert c.total > 0


def test_shape_costs_and_static_footprint():
    n = 1_250_000
    a, b = stream_cost(n, 12), dynamic_cost(n)
    assert a.static_bits == 272_713_845_606
    assert a.persistent_bits == b.persistent_bits == 110_072_726
    assert a.scratch_bits < 10**7 and b.scratch_bits < 10**7
    assert b.cell+2*b.move < 16*10**9
    assert a.total < 6*10**18
    with pytest.raises(ValueError):
        stream_cost(10, 11)
    with pytest.raises(ValueError):
        dynamic_cost(0)


def _edge_pair(before, after, d):
    det = set(before) ^ set(after)
    assert len(det) <= 2
    return sum((site+1) << (d*i) for i, site in enumerate(sorted(det, reverse=True)))


def test_turn_erases_both_old_shape_differences_before_a_superposed_hit_mixes():
    n = 2
    k, d = _dimensions(n)
    c = Circuit()
    middle = _allocate(c, 2*k, d+1)
    bank0, bank1 = _allocate(c, n, 2*d), _allocate(c, n, 2*d)
    start, length, flag = c.allocate(d), c.allocate(d), c.allocate(1)
    endpoint = toggles((1,), n)
    valleys = [toggles(shape, n) for shape in [(), (1,)]]
    peaks = [toggles(shape, n) for shape in [(1, 1), (2,)]]

    def label(rows):
        return [(z >> j) & 1 for z in vertex_words(rows, k, d) for j in range(d+1)]

    def write(c, rows, labels):
        bits = [bit for row in rows for bit in row]
        for dst, u, v in zip(bits, label(labels[0]), label(labels[1]), strict=True):
            if u:
                c.x(dst)
            if u != v:
                c.cx(flag[0], dst)

    def cell(c, left, rows, right):
        # Literal two-mode open transform on this sector, including sign.
        write(c, rows, valleys)
        c.x(flag[0])
        c.h(flag[0])
        c.x(flag[0])
        write(c, rows, peaks)
        for bit, u, v in zip([bit for row in rows for bit in row],
                             label(peaks[0]), label(peaks[1]), strict=True):
            if u != v:
                c.cx(bit, flag[0])
                if u:
                    c.x(flag[0])
                break

    def basis(shape, hit):
        pair = _edge_pair(shape, endpoint, d)
        return basis_index([(bank0[0], 11), (bank1[0], 36),
                            (bank0[1], pair), (bank1[1], pair),
                            (start, 1), (length, 1), (flag, hit),
                            *zip(middle, vertex_words(shape, k, d))])

    turn(c, middle, (bank0, start, length), (bank1, start, length), cell)
    state = {basis(valleys[i], i): 2**-0.5 for i in [0, 1]}
    assert c.simulate(state) == pytest.approx({basis(peaks[1], 0): 1})


def test_run_identity_follows_the_exchanged_edges_then_a_move():
    n = 3
    k, d = _dimensions(n)
    c = Circuit()
    middle, spare = _allocate(c, 2*k, d+1), _allocate(c, 2*k, d+1)
    bank0, bank1 = _allocate(c, n, 2*d), _allocate(c, n, 2*d)
    start, length = c.allocate(d), c.allocate(d)
    empty, one = toggles((), n), toggles((1,), n)
    pair = _edge_pair(empty, one, d)
    left = (bank0, start, length)
    right = (bank1, start, length)

    def cell(c, a, mid, b):
        # For valley empty, left one and right empty, the only peak is one.
        for x, z, w in zip(mid, a, b):
            for y, p, q in zip(x, z, w):
                c.cx(p, y)
                c.cx(q, y)

    initial = c.qubit_count
    turn(c, middle, left, right, cell)
    move(c, middle, spare, left)
    prices = dynamic_cost(n)
    assert c.qubit_count - initial < prices.scratch_bits
    assert GateCount(**c.gate_counts).total <= prices.cell + prices.move + 4*k*(d+1)
    data = [(start, 2), (length, 1), (bank0[2], pair)]
    src = basis_index(data + list(zip(middle, vertex_words(empty, k, d))))
    result = basis_index(data + list(zip(spare, vertex_words(empty, k, d))))
    assert c.simulate_basis(src) == (result, 1)
