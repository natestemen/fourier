"""Independent gate traces for the counted nonrotation kernels."""

from math import pi

import pytest

from experiments import direct_overhead as cost
from experiments import normalized_masses as nm
from experiments.direct_clifford_cost import (
    _ceil_root, _pow2, _sort_cost, finish_branch, start_branch,
)
from experiments.reversible_gate_ir import BooleanBuilder, Circuit, basis_index, word_value
from experiments.reversible_join_probe import bitonic_comparators


def _counts(c):
    gates = c.gate_counts
    return cost.Pair(gates.get("cx", 0), gates.get("ccx", 0))


def _undo(c, start, end):
    c.append(g.inverse() for g in reversed(c.gates[start:end]))


def _and(c, *bits):
    return BooleanBuilder(c).all_bits(bits)


def _eq(c, word, value):
    invert = [x for i, x in enumerate(word) if not (value >> i) & 1]
    for x in invert:
        c.x(x)
    result = _and(c, *word)
    for x in invert:
        c.x(x)
    return result


def _le(c, tag, limit):
    """Compute limit + ~tag + 1, keep only the high carry."""
    result, = c.allocate(1)
    start = len(c.gates)
    a = nm._constant(c, limit, len(tag))
    carry, = c.allocate(1)
    c.x(carry)
    for x, y in zip(a, tag, strict=True):
        c.x(y)
        c.cx(x, y)
        c.cx(x, carry)
        c.ccx(y, carry, x)
        carry = x
    end = len(c.gates)
    c.cx(carry, result)
    _undo(c, start, end)
    return result


def _tag(c, tag, limit):
    nz = _eq(c, tag, 0)
    c.x(nz)
    return _and(c, nz, _le(c, tag, limit))


def _generator_trace(s, axial):
    """Replace the variable angle by pi, giving exchange on nonsingletons."""
    c = Circuit()
    tag, row, col, row2, col2 = words = tuple(c.allocate(s) for _ in range(5))
    f, = c.allocate(1)
    for stage in range(3):
        start = len(c.gates)
        valid = _tag(c, tag, 3)
        lo, _ = nm._add(c, col, row2)
        hi, _ = nm._add(c, col2, row)
        d, _ = nm._sub(c, hi, lo)
        minus, zero, plus = (_eq(c, d, x) for x in ((1 << s)-1, 0, 1))
        for bit in (minus, zero, plus):
            c.x(bit)
        active = _and(c, valid, minus, zero, plus)
        c.x(minus)
        if stage == 1:
            singleton = _and(c, valid, minus)
            if not axial:
                copy = c.allocate(s)
                for a, b in zip(d, copy, strict=True):
                    c.cx(a, b)
                nm._multiply(c, d, copy)
            end = len(c.gates)
            c.z(singleton)
            c.h(f)
            c.cx(active, f)
            c.h(f)
            c.ry(pi, f, active)
        else:
            negative = _and(c, active, d[-1])
            end = len(c.gates)
            c.cx(negative, f)
        _undo(c, start, end)
        if stage < 2:
            for x, y in zip(row+col, row2+col2, strict=True):
                c.cx(x, y)
                c.ccx(f, y, x)
                c.cx(x, y)
    return c, words


@pytest.mark.parametrize("s", [4, 8])
@pytest.mark.parametrize("axial", [True, False])
def test_generator_matches_exchange_and_phase(s, axial):
    c, words = _generator_trace(s, axial)
    assert _counts(c) == cost._generator(s, axial)
    for tag in (0, 1, 3, 4):
        for row, col, row2, col2 in ((1, 2, 2, 1), (2, 1, 1, 2), (1, 2, 2, 2), (1, 1, 1, 2)):
            d = col2+row-col-row2
            active = 1 <= tag <= 3
            values = (tag, row, col, row2, col2)
            start = basis_index(zip(words, values))
            if active and abs(d) > 1:
                values = (tag, row2, col2, row, col)
            final = basis_index(zip(words, values))
            phase = -1 if active and d == -1 else 1
            out = c.simulate({start: 1}, cutoff=1e-14)
            assert out == pytest.approx({final: phase}, abs=1e-12)


def _prefixes(c, word, capacity, enabled=None):
    # A public tree node acts on the midpoint bit only. Z substitutes
    # for the controlled rotation's use of the predicate.
    for midpoint in range(1, capacity):
        i = (midpoint & -midpoint).bit_length()-1
        start = len(c.gates)
        bits = word[:i]+word[i+1:]
        if enabled is not None:
            bits += (enabled,)
        prefix = (midpoint - (1 << i)) >> 1
        if enabled is not None:
            prefix |= 1 << (len(bits)-1)
        control = _eq(c, bits, prefix)
        end = len(c.gates)
        c.z(control)
        _undo(c, start, end)


@pytest.mark.parametrize("s,t", [(4, 2), (7, 4), (8, 6)])
def test_branch_tag_and_reflection_traces(s, t):
    k = 1 << t
    c = Circuit()
    added, row, col, ordinal = (c.allocate(w) for w in (s, s, s, t))
    slots = [(c.allocate(1)[0], c.allocate(s), c.allocate(s)) for _ in range(k)]
    q = start_branch(c, added)
    _prefixes(c, ordinal, k, q)
    finish_branch(c, q, slots, ordinal, added, (row, col))
    branch, reflect = cost._per_capacity(s, k)
    assert _counts(c) == branch
    d = 1 << (s-2)
    tag, flag = c.allocate(s), c.allocate(1)
    _prefixes(c, tag, d)
    tags = 2*(d-1)*cost._public_eq(s-1)
    assert _counts(c) == branch + tags
    start = len(c.gates)
    live = _tag(c, tag, d-1)
    ready = _eq(c, added+row+col+ordinal+flag, 0)
    source = _and(c, live, ready)
    end = len(c.gates)
    c.z(source)
    _undo(c, start, end)
    start = len(c.gates)
    target = _eq(c, tag+flag, 0)
    end = len(c.gates)
    c.z(target)
    _undo(c, start, end)
    assert _counts(c) == branch + tags + reflect


@pytest.mark.parametrize("u", [4, 16, 80])
def test_distinct_angle_operands_and_mass_sum(u):
    c = Circuit()
    left, right = c.allocate(u), c.allocate(u)
    parent, _ = nm._add(c, left, right)
    for x in left + parent:
        c.cx(x, c.allocate(1)[0])
    _undo(c, 0, len(c.gates))
    assert _counts(c) == 2*cost._add(u) + cost.Pair(cx=4*u)


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("fields", [1, 2])
def test_bitonic_sort_preserves_payload_and_releases_decisions(size, fields):
    s = 4
    width = 3*s+1
    c = Circuit()
    records = [c.allocate(width) for _ in range(size)]

    def key(record):
        return record[:fields*s] + record[-1:]

    # Include key ties, distinct payloads and inactive records with small rows.
    labels = (3, 1, 1, 0, 7, 0, 5, 1)
    rows = (1, 2, 1, 0, 2, 0, 2, 1)
    values = [labels[i] + (rows[i] << s) + (i << (2*s)) + ((rows[i] == 0) << (3*s))
              for i in range(size)]
    src = basis_index(zip(records, values))
    decisions = cost.emit_sort(c, records, key)
    mid, phase = c.simulate_basis(src)
    assert phase == 1
    assert c.qubit_count == size*width + len(decisions) + 1
    assert len(decisions) == size*(size.bit_length()-1)*size.bit_length()//4

    keys = [word_value(src, key(record)) for record in records]
    for wire, (i, j, asc) in zip(decisions, bitonic_comparators(size), strict=True):
        swap = keys[i] > keys[j] if asc else keys[j] > keys[i]
        assert word_value(mid, (wire,)) == swap
        if swap:
            keys[i], keys[j] = keys[j], keys[i]
            values[i], values[j] = values[j], values[i]
    assert [word_value(mid, key(r)) for r in records] == sorted(keys)
    assert [word_value(mid, r) for r in records] == values
    inverse = c.inverse()
    cost.emit_sort(c, records, key, decisions=decisions)
    assert c.gates[len(inverse.gates):] == inverse.gates
    assert c.simulate_basis(src) == (src, 1)
    assert _counts(c) == cost._sort(s, size, fields*s+1)
    assert c.allocate(len(decisions)) == decisions


@pytest.mark.parametrize("n", [1, 2, 3, 8, 9, 17, 65, 1001])
def test_block_sums_against_individual_stages(n):
    p, b = 43, 49
    s = n.bit_length()+2
    u = b+1+_ceil_root(2*n).bit_length()
    actual = cost.overhead(n, p, b)
    branch = reflect = weight = tags = generator = extra = sorts = cost.Pair()
    if n > 1:
        final = _pow2(2*n)
        sorts += 2*(cost._sort(s, final, 2*s+1) + cost._sort(s, final, s+1))
    for m in range(2, n+1):
        r = _ceil_root(m)
        k, d = _pow2(_ceil_root(2*m)+1), _pow2(m+1)
        c = 2*r+1
        generator += c*(m-1)*cost._generator(s, False)
        branch += c*(cost._branch_scans(s, k) + 2*(k-1)*cost._public_eq(k.bit_length()-1))
        reflect += r*cost._per_capacity(s, k)[1]
        tags += 2*c*(d-1)*cost._public_eq(s-1)
        sorts += 2*cost._sort(s, _pow2(2*m), s+1)
        factors = 2*k*(k-1)*cost._factor(s, b)
        weight += factors + (k-1)*(2*cost._add(u) + cost.Pair(cx=4*u))
        extra += factors + cost.Pair(cx=2*k*(b+1))
    assert (actual.generators, actual.branching, actual.reflections) == (generator, branch, reflect)
    assert (actual.weights, actual.tags) == (weight, tags)
    assert actual.sorts == sorts
    assert actual.counted == generator + branch + reflect + tags + weight + sorts
    assert cost.stream_extra(n, b) == extra
    assert actual.total == actual.counted + actual.bookkeeping
    assert actual.total == cost.Pair(actual.cx, actual.ccx)
    if n == 1:
        assert actual.total == extra == cost.Pair()


@pytest.mark.parametrize("s,b", [(4, 1), (4, 32), (10, 80), (24, 144)])
def test_nonrotation_pairs_fit_the_old_gate_ceilings(s, b):
    def price(pair):
        return pair.cx + 15*pair.ccx

    assert price(cost._factor(s, b)) <= 300*s + 100*(s+2)*(b+s+1)
    assert price(cost._generator(s, False)) <= 200*s*s+5000*s
    assert price(cost._generator(s, True)) <= 5000*s
    for k in [4, 8, 1 << (s//2)]:
        branch, reflect = cost._per_capacity(s, k)
        assert price(branch) <= 500*s*k + 200*s*(k-1)
        assert price(reflect) <= 1000*s
        assert price(cost._sort(s, k, 2*s+1)) <= _sort_cost(k, s)
        assert price(cost._corners(s, k)) <= 15000*s*k
        assert price(cost._final(s, k)) <= 10000*s*k


@pytest.mark.parametrize("invalid", [0, True, 3.5])
def test_bad_degree_or_precision(invalid):
    with pytest.raises(ValueError):
        cost.overhead(invalid, 1, 1)
    with pytest.raises(ValueError):
        cost.overhead(2, invalid, 1)
    with pytest.raises(ValueError):
        cost.stream_extra(2, invalid)
