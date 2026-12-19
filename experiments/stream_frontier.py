"""A moving Maya vertex and two banks of sparse toggle differences.

The cell and boundary prices here are additive to the open-cell kernel
and the signed-word conversion, respectively. Dynamic addresses are
supplied by a read-only schedule. The static schedule pays to derive them.
See docs/qft/compiler/stream-frontier.md.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

from .open_cell_cost import _pack, _switches
from .shared_lookup_cost import _ceil_pow2, _merge, _merge_size
from .slab_crossover import _bands


@dataclass(frozen=True)
class Dynamic:
    cell: int
    move: int
    boundary: int
    persistent_bits: int
    scratch_bits: int


@dataclass(frozen=True)
class Stream:
    total: int
    cells: int
    moves: int
    runs: int
    hits: int
    static_bits: int
    persistent_bits: int
    scratch_bits: int


def _dimensions(n):
    if type(n) is not int or n < 1:
        raise ValueError("positive grid size required")
    return 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()


def _window(slots, k, d):
    """One gather, masked swap and entire reversal. No charging padded holes."""
    c = min(slots, 2*k)
    lanes = _ceil_pow2(c)
    u = lanes.bit_length()-1
    # Lane i requests row start_high + [i < start_low].
    flags = lanes*(23*u+17*(d-u)) + c*23*d
    swaps = max(0, slots-lanes) + lanes*u-(lanes-1) + c
    return 2*(flags + 34*d*swaps), 6*d*lanes


def _difference(k, d, vertex):
    """XOR a canonical symmetric difference. Inputs are always recovered."""
    half = _ceil_pow2((4 if vertex else 2)*k)
    size, width = 2*half, half.bit_length()
    pairs = _merge_size(half, half)
    read = size*(60*d+50) + 39*d*pairs + _pack(size, d+1)
    # For a vertex, decode the one-based sites and write an active bit.
    if vertex:
        read += 2*k*20*d
    write = 2*k*(15*d+1) if vertex else 4*k*15*d
    bits = d*pairs + size*(12*d+4*width+24) + 3*_switches(size)
    return 2*read + write, bits


def _prices(n, slots, move_slots, addresses):
    k, d = _dimensions(n)
    gather, g_work = _window(slots, k, d)
    transport, t_work = _window(move_slots, k, d)
    vertex, v_work = _difference(k, d, True)
    edge, e_work = _difference(k, d, False)
    persistent = 4*n*d + 2*k*(d+1)
    # Two gathered edges, two neighbors, one comparison tape at a time.
    scratch = (8*k*d+4*k*(d+1) + max(2*g_work, t_work) + max(v_work, e_work)
               + (32*d if addresses else 0))
    return Dynamic(
        2*(gather+addresses)+4*(vertex+edge),
        transport+addresses+2*vertex,
        gather+addresses+vertex+edge,
        persistent, scratch,
    )


@lru_cache(maxsize=256)
def dynamic_cost(n):
    """Two n-box banks. Include both directions per use. Exclude address generation.

    A cell and a boundary use axis-local starts. A move may cross either
    axis, with a start in their concatenation. Supply the full seed length,
    or zero for an inactive event. Each (start, length) uses d bits apiece.
    """
    _dimensions(n)
    return _prices(n, n, 2*n, 0)


def stream_cost(n, chunks):
    """Static grid. Replace all stored vertices, add total gates, retain hit slots.

    runs is the number of edges in one region. Hits is the larger of the
    regions' hit counts. The storage comparison excludes these hit bits.
    """
    k, d = _dimensions(n)
    m = chunks
    if type(m) is not int or not 2 <= m <= n:
        raise ValueError("need 2 <= chunks <= n")
    w = (n+m-1)//m
    height = columns = first = second = 0
    for _, h, v in _bands(w):
        first += height*v
        height += h
        second += height*v
        columns += v
    runs = m*(height+columns)
    cells = m*m*(first+second)
    last = w - (1 << (w.bit_length()-1)) + 1
    positive = runs - m*last
    moves = 2*(cells+runs-positive)
    # Both axes are chunk-local. Short final chunks may use zero padding.
    prices = _prices(n, w, w, 400*d*w)
    gates = (cells*prices.cell + moves*prices.move + 4*runs*prices.boundary
             + 4*(d+1))
    return Stream(gates, cells, moves, runs, m*m*second, 2*k*(d+1)*(runs+1),
                  prices.persistent_bits, prices.scratch_bits+4*d)


def address(shape, band, slot, horizontal):
    """Axis-local (start, seed length) within one chunk, zero-based slots."""
    r = 1 << band
    if horizontal:
        i = r-1+slot
        return sum(shape[:i]), shape[i] if i < len(shape) else 0
    rows = shape[r-1:2*r-1]
    start = sum(shape[:r-1])+sum(min(t, slot) for t in rows)
    return start, sum(t > slot for t in rows)


class _Tape:
    """Keep scratch through use, reverse the preparation, release only its wires."""

    def __init__(self, circuit):
        self.c = circuit
        self.start = len(circuit.gates)
        self.work = []

    def new(self, width):
        word = self.c.allocate(width)
        self.work.extend(word)
        return word

    def freeze(self):
        self.end = len(self.c.gates)

    def close(self):
        self.c.append(g.inverse() for g in reversed(self.c.gates[self.start:self.end]))
        self.c.release(self.work)

    def bit(self):
        return self.new(1)[0]

    def constant(self, value, width):
        word = self.new(width)
        for j, bit in enumerate(word):
            if (value >> j) & 1:
                self.c.x(bit)
        return word

    def greater(self, a, b):
        # Carry out of a + ~b, using c XOR ((a XOR c) AND (~b XOR c)).
        carry = None
        for x, y in zip(a, b, strict=True):
            new = self.bit()
            self.c.x(y)
            if carry is not None:
                self.c.cx(carry, x)
                self.c.cx(carry, y)
                self.c.cx(carry, new)
            self.c.ccx(x, y, new)
            if carry is not None:
                self.c.cx(carry, y)
                self.c.cx(carry, x)
            self.c.x(y)
            carry = new
        return carry

    def advance(self, word, flag, *, backward=False):
        """Out-of-place word +/- one bit, wrapping on overflow."""
        carry, out = flag, self.new(len(word))
        for x, y in zip(word, out):
            self.c.cx(x, y)
            self.c.cx(carry, y)
            z = self.bit()
            if backward:
                self.c.x(x)
            self.c.ccx(x, carry, z)
            if backward:
                self.c.x(x)
            carry = z
        return out

    def swap(self, flag, a, b):
        for x, y in zip(a, b, strict=True):
            self.c.cx(x, y)
            self.c.ccx(flag, y, x)
            self.c.cx(x, y)

    def equal(self, a, b):
        eq = None
        for x, y in zip(a, b, strict=True):
            same = self.bit()
            self.c.x(same)
            self.c.cx(x, same)
            self.c.cx(y, same)
            if eq is not None:
                nxt = self.bit()
                self.c.ccx(eq, same, nxt)
                same = nxt
            eq = same
        return eq

    def nonzero(self, word):
        flag = word[0]
        for bit in word[1:]:
            nxt = self.bit()
            self.c.cx(flag, nxt)
            self.c.cx(bit, nxt)
            self.c.ccx(flag, bit, nxt)
            flag = nxt
        return flag

    def survivors(self, words):
        """Each positive key occurs at most twice in the merged input."""
        matches = [self.equal(a, b) for a, b in zip(words, words[1:])]
        marks = []
        for i, word in enumerate(words):
            flag = self.nonzero(word)
            for same in matches[max(0, i-1):i+1]:
                nxt = self.bit()
                self.c.x(same)
                self.c.ccx(same, flag, nxt)
                self.c.x(same)
                flag = nxt
            # nonzero on a one-bit word can alias the input word.
            mark = self.bit()
            self.c.cx(flag, mark)
            marks.append(mark)
        return marks

    def pack(self, words, flags):
        """Switch records to exclusive rank modulo the current segment size."""
        count = self.new(len(words).bit_length())
        ranks = []
        for flag in flags:
            ranks.append(count[:-1])
            count = self.advance(count, flag)
        for bit in range(len(words).bit_length()-1):
            h = 1 << bit
            for start in range(0, len(words), 2*h):
                for i in range(start, start+h):
                    j = i+h
                    a, b, do = self.new(3)
                    self.c.ccx(flags[i], ranks[i][bit], a)
                    self.c.x(ranks[j][bit])
                    self.c.ccx(flags[j], ranks[j][bit], b)
                    self.c.x(ranks[j][bit])
                    self.c.cx(a, do)
                    self.c.cx(b, do)
                    self.c.ccx(a, b, do)
                    self.swap(do, words[i]+(flags[i],)+ranks[i][bit+1:],
                              words[j]+(flags[j],)+ranks[j][bit+1:])


@contextmanager
def pulled(circuit, bank, start, length, edge):
    """Temporarily swap a quantum interval of 2d-bit records into a clean edge.

    The caller may change the pulled records but must keep their padded
    suffix zero. The address words, bank, and routing history are read-only
    while the edge is in use. The slot cap is half the edge word count.
    """
    d, slots = len(start), len(bank)
    if (not 0 < slots < 1 << d or len(length) != d or not edge or len(edge) % 2
            or any(len(z) != 2*d for z in bank) or any(len(z) != d for z in edge)):
        raise ValueError("expected a nonempty bank of double words and paired edge words")
    t = _Tape(circuit)
    c = min(slots, len(edge)//2)
    lanes = _ceil_pow2(c)
    u = lanes.bit_length()-1
    data = list(bank)+[t.new(2*d) for _ in range(lanes-slots)]
    if slots > lanes:
        for i in range(lanes):
            carry = t.greater(start[:u], t.constant(i, u)) if u else t.bit()
            row = t.advance(start[u:], carry)
            for j, bit in enumerate(row):
                step = lanes << j
                for lo in range(i, slots-step, 2*step):
                    t.swap(bit, data[lo], data[lo+step])
    for j in range(u):
        step = 1 << j
        for lo in range(step):
            for i in range(lo, lanes-step, step):
                t.swap(start[j], data[i], data[i+step])
    for i in range(c):
        active = t.greater(length, t.constant(i, d))
        t.swap(active, data[i], edge[2*i]+edge[2*i+1])
    t.freeze()
    try:
        yield
    finally:
        t.close()


def xor_difference(circuit, left, right, dest, *, vertex):
    """XOR V+E -> V (vertex=True) or V+V -> E. All lists are decreasing.

    Each vertex record is (little-endian site bits, live bit). An edge
    record is the little-endian site plus one. All padding is zero.
    """
    if not left or len(left) % 2:
        raise ValueError("expected an even nonzero vertex capacity")
    k, d = len(left)//2, len(left[0])-1
    v, e = (2*k, d+1), (4*k, d)
    for data, (rows, bits) in [(left, v), (right, e if vertex else v),
                               (dest, v if vertex else e)]:
        if d <= 0 or len(data) != rows or any(len(z) != bits for z in data):
            raise ValueError("incompatible toggle widths")
    t = _Tape(circuit)
    half = _ceil_pow2(len(right))
    words = []
    for data in (left, right):
        for row in data:
            if len(row) == d+1:
                words.append(t.advance(row[:-1], row[-1]))
            else:
                fresh = t.new(d)
                for x, y in zip(row, fresh):
                    circuit.cx(x, y)
                words.append(fresh)
        words.extend(t.new(d) for _ in range(half-len(data)))
    for i, j in _merge(tuple(range(half)), tuple(range(half, 2*half))):
        flag = t.greater(words[j], words[i])
        t.swap(flag, words[i], words[j])
    flags = t.survivors(words)
    t.pack(words, flags)
    output = words[:len(dest)]
    if vertex:
        output = [t.advance(word, live, backward=True) for word, live in zip(output, flags)]
    t.freeze()
    for word, active, row in zip(output, flags, dest):
        for x, y in zip(word, row):
            circuit.ccx(active, x, y)
        if vertex:
            circuit.cx(active, row[-1])
    t.close()


def _local_edge(c, middle):
    return tuple(c.allocate(len(middle[0])-1) for _ in range(2*len(middle)))


def _release(c, *lists):
    c.release(bit for rows in lists for word in rows for bit in word)


def move(c, middle, spare, request):
    """Step over one edge and exchange public names of clean and occupied lists."""
    edge = _local_edge(c, middle)
    with pulled(c, *request, edge):
        xor_difference(c, middle, edge, spare, vertex=True)
        xor_difference(c, spare, edge, middle, vertex=True)
    _release(c, edge)
    return spare, middle


def turn(c, middle, first, second, cell):
    """Expose three vertices around a cell callback. Addresses follow the runs.

    Requests are triples (bank, start, length), on disjoint banks. The first
    edge precedes the second on input and follows it on output. The callback
    owns the physical hit and any validity controls. It preserves both neighbors.
    """
    a, b = _local_edge(c, middle), _local_edge(c, middle)
    left = tuple(c.allocate(len(z)) for z in middle)
    right = tuple(c.allocate(len(z)) for z in middle)
    with pulled(c, *first, a), pulled(c, *second, b):
        for edge, neighbor in [(a, left), (b, right)]:
            xor_difference(c, middle, edge, neighbor, vertex=True)
            xor_difference(c, middle, neighbor, edge, vertex=False)
        cell(c, left, middle, right)
        for edge, neighbor in [(a, right), (b, left)]:
            xor_difference(c, middle, neighbor, edge, vertex=False)
            xor_difference(c, middle, edge, neighbor, vertex=True)
    _release(c, a, b, left, right)
