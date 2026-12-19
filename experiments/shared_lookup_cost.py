"""Reversible read / controlled use / inverse read, excluding the controlled use.

The caller supplies a read-only table of computational-basis words, possibly
in superposition. A coherent control computation prepares one word per
request on clean ancillary wires and can retain its garbage through use.
The literal adjoint erases all the scratch, including the answer. The
consumer may only *control* on these words. These counts are specific to
the templates below, not lower bounds on all possible lookup circuits.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

if __package__:
    from .audit_lookup import Lookup, Record
    from .reversible_join_probe import bitonic_comparators
else:
    from audit_lookup import Lookup, Record
    from reversible_join_probe import bitonic_comparators


@dataclass(frozen=True)
class GateCount:
    x: int = 0
    cx: int = 0
    ccx: int = 0

    def __add__(self, other):
        return GateCount(self.x+other.x, self.cx+other.cx, self.ccx+other.ccx)

    def __mul__(self, repeats):
        return GateCount(self.x*repeats, self.cx*repeats, self.ccx*repeats)

    __rmul__ = __mul__

    @property
    def total(self):
        return self.x + self.cx + 15*self.ccx

    @property
    def t_count(self):
        return 7*self.ccx

    @property
    def relative_total(self):
        # A relative-phase CCX permutes the basis with an input-dependent
        # phase. Those phases cancel across the read-only use and adjoint.
        return self.x + self.cx + 9*self.ccx

    @property
    def relative_t_count(self):
        return 4*self.ccx


def _validate(*args):
    if any(type(a) is not int or a <= 0 for a in args):
        raise ValueError("positive integer capacities are required")


def _ceil_pow2(n):
    return 1 << (n-1).bit_length()


def _sort_size(n):
    d = n.bit_length()-1
    return n*d*(d+1)//4


def _merge_size(left, right):
    """Odd-even merge of two nonempty (possibly unequal) power-of-two lists."""
    small, large = sorted((left, right))
    depth = small.bit_length()-1
    return large + depth*((small+large)//2) - (small-1)


def _merge(left, right):
    if len(left) == 1:
        wires = left + right
        yield from zip(wires, wires[1:])
    elif len(right) == 1:
        wires = left + right
        yield from zip(wires[-2::-1], wires[:0:-1])
    else:
        yield from _merge(left[::2], right[::2])
        yield from _merge(left[1::2], right[1::2])
        wires = left + right
        yield from zip(wires[1::2], wires[2::2])


def _greater(k):
    # Negate the second operand and compute successive carries. Beyond
    # bit zero, maj(a,b,c) = ((a xor c) and (b xor c)) xor c.
    return GateCount(2*k, 5*(k-1), k)


def _swap(b):
    return GateCount(0, 2*b, b)


def _merged(t, q, k, b):
    # The table is sorted by (inactive, key), inactive tail included.
    # Query labels are copied. Table inputs can move until the adjoint.
    a, p = _ceil_pow2(t), _ceil_pow2(q)
    n = a+p
    return 2*(
        GateCount(a-t + 2*p-q, q*(k+1))
        + _sort_size(p)*(_greater(k+1) + _swap(k+1) + _swap(b))
        + _merge_size(a, p)*(_greater(k+2) + _swap(k+2+b) + _swap(b))
        + (n-1)*GateCount(k+2, 2*k, k+1+b)
    )


def _audited(t, q, k, b):
    """Two complete audit_lookup.Lookup calls, including both internal tapes."""
    n = _ceil_pow2(t+q)
    forward = (
        GateCount(n-t)
        + _sort_size(n)*(GateCount(2*(k+2), 0, 3*(k+2)) + _swap(k+2+b) + _swap(b))
        + n*GateCount(4, 0, 1+b) + (n-1)*GateCount(k+2, 2*(k+1), k+2+b)
    )
    return 2*(2*forward+GateCount(0, q*b))


@lru_cache(maxsize=131072)
def read_cost(rows, queries, key_bits, value_bits, *, method='best'):
    """Table sorted by (inactive,key), unique active keys, arbitrary requests.

    The direct scan forms XOR answers from matching records. The merge
    routes consecutive duplicate queries from the preceding slot. Only
    live query addresses can receive a payload. Misses read zero.
    """
    _validate(rows, queries, key_bits, value_bits)
    t, q, k, b = rows, queries, key_bits, value_bits
    if method == 'audit':
        return _audited(t, q, k, b)
    scan = 2*t*q*GateCount(k+4, 2*k, k+1+b)
    if method == 'scan':
        return scan
    merge = _merged(t, q, k, b)
    if method == 'merge':
        return merge
    if method == 'best':
        return min(scan, merge, key=lambda g: g.total)
    raise ValueError("unknown read template")


@lru_cache(maxsize=131072)
def fixed_read_cost(rows, queries, value_bits, *, method='best'):
    """Dense rank-indexed table with no supplied keys and valid query ranks.

    Rows are an exact power of two. A disabled particle may use rank zero
    and mask its later update. The unary option writes all query answers by
    one controlled XOR per row per query. For the merged option, prepare
    explicit public source keys and clear them after the adjoint. Both
    include dedicated answer wires, even when the table has one row.
    """
    _validate(rows, queries, value_bits)
    if rows & (rows-1):
        raise ValueError("fixed rows must be a power of two")
    if method not in ('best', 'unary', 'merge'):
        raise ValueError("unknown fixed read template")
    if rows == 1:
        return GateCount(cx=2*queries*value_bits)
    # Root: 2 CX and one X to write both selectors, d >= 1.
    # Each additional split writes r = parent & bit, parent ^= r.
    unary = 2*queries*GateCount(1, rows, rows-2+rows*value_bits)
    if method == 'unary':
        return unary
    k = rows.bit_length()-1
    merge = _merged(rows, queries, k, value_bits) + GateCount(x=rows*k)
    if method == 'merge':
        return merge
    return min(unary, merge, key=lambda g: g.total)


class ReadCircuit(Lookup):
    """Small literal X/CX/CCX compute tape for testing the analytic counts.

    Follow the tape by a read-only consumer then the reversed tape. This
    class shares only the allocator, swap and simulation primitives with
    audit_lookup.Lookup. The oracle interface is different.
    """
    def __init__(self, rows, queries, key_bits, value_bits, method):
        _validate(rows, queries, value_bits)
        fixed = method.startswith('fixed_')
        if fixed and (rows & (rows-1) or key_bits != rows.bit_length()-1):
            raise ValueError("fixed table must have exactly 2^key_bits entries")
        if not fixed:
            _validate(key_bits)
        self.gates, self.width = [], 0
        self.table = [self._row(key_bits, value_bits) for _ in range(rows)]
        self.queries = [self._row(key_bits, 0) for _ in range(queries)]
        if fixed and rows == 1:
            self.answers = [self._alloc(value_bits) for _ in self.queries]
            for out in self.answers:
                for x, y in zip(self.table[0].data, out):
                    self._emit(y, x)
        elif method == 'fixed_unary':
            self.answers = [self._alloc(value_bits) for _ in self.queries]
            for q, out in zip(self.queries, self.answers):
                self._unary(q, out)
        elif method in ('merge', 'fixed_merge'):
            if fixed:
                for rank, r in enumerate(self.table):
                    for bit, wire in enumerate(r.key):
                        if rank >> bit & 1:
                            self._emit(wire)
            self._join(key_bits, value_bits)
        elif method == 'scan':
            self.answers = [self._alloc(value_bits) for _ in self.queries]
            for q, out in zip(self.queries, self.answers):
                for r in self.table:
                    self._emit(q.inactive)
                    self._emit(r.inactive)
                    match = self._match(r.key, q.key, (q.inactive, r.inactive))
                    self._emit(q.inactive)
                    self._emit(r.inactive)
                    for x, y in zip(r.data, out):
                        self._emit(y, match, x)
        else:
            raise ValueError("unknown tape")

    def _row(self, k, b):
        return Record(self._alloc(k), self._alloc(b), *self._alloc(2))

    def _unary(self, q, out):
        a, b = self._alloc(2)
        self._emit(a, q.key[-1])
        self._emit(a)
        self._emit(b, q.key[-1])
        level = [a, b]
        for bit in reversed(q.key[:-1]):
            nxt = []
            for left in level:
                right, = self._alloc(1)
                self._emit(right, left, bit)
                self._emit(left, right)
                nxt.extend((left, right))
            level = nxt
        for flag, row in zip(level, self.table):
            for src, dst in zip(row.data, out):
                self._emit(dst, flag, src)

    def _compare(self, a, b):
        carry = None
        for x, y in zip(a, b):
            new, = self._alloc(1)
            self._emit(y)
            if carry is not None:
                self._emit(x, carry)
                self._emit(y, carry)
                self._emit(new, carry)
            self._emit(new, x, y)
            if carry is not None:
                self._emit(x, carry)
                self._emit(y, carry)
            self._emit(y)
            carry = new
        return carry

    def _match(self, a, b, start):
        flag, = self._alloc(1)
        self._emit(flag, *start)
        for x, y in zip(a, b):
            equal, new = self._alloc(2)
            self._emit(equal)
            self._emit(equal, x)
            self._emit(equal, y)
            self._emit(new, equal, flag)
            flag = new
        return flag

    def _join(self, k, b):
        a, p = _ceil_pow2(len(self.table)), _ceil_pow2(len(self.queries))
        records = list(self.table)
        for _ in range(a-len(records)):
            extra = self._row(k, b)
            self._emit(extra.inactive)
            records.append(extra)
        for i in range(p):
            rec = self._row(k, b)
            self._emit(rec.query)
            if i < len(self.queries):
                q = self.queries[i]
                for x, y in zip(q.key+(q.inactive,), rec.key+(rec.inactive,)):
                    self._emit(y, x)
            else:
                self._emit(rec.inactive)
            records.append(rec)

        tape = []
        for i, j, asc in bitonic_comparators(p):
            x, y = (records[a+i], records[a+j]) if asc else (records[a+j], records[a+i])
            left, right = x.sort_key[1:], y.sort_key[1:]
            swap = self._compare(left, right)
            self._swap(swap, left, right)
            tape.append((swap, x, y))
        for i, j in _merge(tuple(range(a)), tuple(range(a, a+p))):
            x, y = records[i], records[j]
            swap = self._compare(x.sort_key, y.sort_key)
            self._swap(swap, x.wires, y.wires)
            tape.append((swap, x, y))
        for prev, cur in zip(records, records[1:]):
            self._emit(cur.inactive)
            flag = self._match(prev.key, cur.key, (cur.query, cur.inactive))
            self._emit(cur.inactive)
            for x, y in zip(prev.data, cur.data):
                self._emit(y, flag, x)
        for swap, x, y in reversed(tape):
            self._swap(swap, x.data, y.data)
        self.answers = [r.data for r in records[a:a+len(self.queries)]]


def cell_histogram(n, chunks):
    """Number of padded cells with each exact public particle capacity."""
    _validate(n, chunks)
    if not 2 <= chunks <= n:
        raise ValueError("expected 2 <= chunks <= n")
    w = (n+chunks-1)//chunks
    k = 1+(isqrt(1+8*n)-1)//2
    reaches = []
    for p in range(1, min(w, k)+1):
        total = prev = 0
        for j in range(w.bit_length()):
            r = 1 << j
            height = min(r, w-r+1)
            rows = max(0, min(height, w//p-r+1))
            cols = w//(r+p-1) if p <= height else 0
            total += cols*(2*prev+rows)
            prev += rows
        reaches.append(chunks**2*total)
    reaches.append(0)
    return {p: hi-lo for p, (hi, lo) in enumerate(zip(reaches, reaches[1:]), 1) if hi != lo}


def grid_cost(n, chunks, angle_bits, rounds, *, descriptors=True, method='best'):
    """Lookup subtotal only for a one-grid walk with precomputed angle words.

    Both directions together use 4t+2 launches per cell. Each coordinate
    layer reads the precomputed angle of a d-bit label's parent prefix.
    At most min(2^j,K) such parents are occupied at depth j. Each descriptor
    layer uses a (source label, descriptor prefix) key, with one row per
    mode and padded prefix. The source label includes a star bit. The
    tables must be sorted and padded before this subtotal starts.
    """
    _validate(angle_bits, rounds)
    d, k = (2*n).bit_length(), 1+(isqrt(1+8*n)-1)//2
    levels = [(min(k, 1 << j), max(1, j)) for j in range(d)]
    if descriptors:
        levels += [(k << j, d+1+j) for j in range((4*d-1).bit_length())]
    total = GateCount()
    for p, cells in cell_histogram(n, chunks).items():
        for rows, keys in levels:
            total += cells*read_cost(rows, p, keys, angle_bits, method=method)
    return (4*rounds+2)*total


def rank_grid_cost(n, chunks, value_bits, rounds, *, method='best'):
    """Only the fixed-address dyadic rank pivots, not arithmetic or angles."""
    _validate(value_bits, rounds)
    k = 1+(isqrt(1+8*n)-1)//2
    total = GateCount()
    for p, cells in cell_histogram(n, chunks).items():
        for j in range((k-1).bit_length()):
            total += cells*fixed_read_cost(1 << j, p, value_bits, method=method)
    return (4*rounds+2)*total
