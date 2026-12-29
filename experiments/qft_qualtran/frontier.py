"""Reversible frontier operations with quantum addresses and payloads."""
from functools import cached_property

from attrs import frozen

from ..shared_lookup_cost import _merge
from ..stream_frontier import _Tape
from .boolean import BooleanBloq, Profile, Tape, chunks


class Ops(_Tape):
    """Use the original carry, comparison and compaction gates on a private tape."""

    def __init__(self, circuit):
        self.c = circuit

    def new(self, width):
        return self.c.allocate(width)

    def mask(self, flag, word):
        result = self.new(len(word))
        for x, y in zip(word, result):
            self.c.ccx(flag, x, y)
        return result

    def and2(self, left, right):
        bit = self.bit()
        self.c.ccx(left, right, bit)
        return bit


@frozen
class Window(BooleanBloq):
    """Open a mutable interval in place. Invert after the consuming operation.

    Pad a short bank to a full lane group on the interface. The exposed
    edge can be written before the inverse and need not retain its input.
    """

    n: int
    k: int
    d: int
    inverse: bool = False

    @property
    def widths(self):
        size = max(self.n, self.lanes)
        return dict(start=self.d, length=self.d, bank=2*self.d*size, edge=4*self.k*self.d)

    @property
    def lanes(self):
        return 1 << (min(2*self.k, self.n)-1).bit_length()

    def adjoint(self):
        return Window(self.n, self.k, self.d, not self.inverse)

    def write(self, c, start, length, bank, edge):
        t = Ops(c)
        d, lanes = self.d, self.lanes
        u = lanes.bit_length()-1
        data, dest = chunks(bank, 2*d), chunks(edge, 2*d)

        def swap(flag, left, right):
            for x, y in zip(left, right, strict=True):
                c.swap(flag, x, y)

        if self.n > lanes:
            for i in range(lanes):
                carry = t.greater(start[:u], t.constant(i, u))
                for j, bit in enumerate(t.advance(start[u:], carry)):
                    step = lanes << j
                    for x in range(i, self.n-step, 2*step):
                        swap(bit, data[x], data[x+step])
        for j in range(u):
            step = 1 << j
            for offset in range(step):
                for i in range(offset, lanes-step, step):
                    swap(start[j], data[i], data[i+step])
        for i in range(min(self.n, 2*self.k)):
            swap(t.greater(length, t.constant(i, d)), data[i], dest[i])
        if self.inverse:
            c.middle.reverse()

    @cached_property
    def profile(self):
        # Each comparison retains the carry bits, each advance its result
        # and carries. Sum the comparator constants across all lanes.
        L, d, count = self.lanes, self.d, min(self.n, 2*self.k)
        u = L.bit_length()-1
        rows = L if self.n > L else 0
        swaps = max(0, self.n-L)+L*u-L+1+count
        return Profile(work=(rows+count)*2*d,
                       x=rows*(2*u)+L*u//2*(rows > 0)+2*d*count
                         +sum(i.bit_count() for i in range(count)),
                       cx=rows*(5*(u-1)+2*(d-u))+count*5*(d-1),
                       products=(rows+count)*d, swaps=2*d*swaps)


@frozen
class Difference(BooleanBloq):
    """XOR the decreasing symmetric difference of two Maya toggle lists."""

    k: int
    d: int
    vertex: bool

    @property
    def widths(self):
        v, e = 2*self.k*(self.d+1), 4*self.k*self.d
        return dict(left=v, right=e if self.vertex else v, out=v if self.vertex else e)

    def write(self, c, left, right, out):
        t, d = Ops(c), self.d
        a = chunks(left, d+1)
        b = chunks(right, d if self.vertex else d+1)
        dest = chunks(out, d+1 if self.vertex else d)
        half = 1 << (len(b)-1).bit_length()
        words = []
        for data in (a, b):
            for row in data:
                if len(row) == d+1:
                    words.append(t.advance(row[:-1], row[-1]))
                else:
                    copy = t.new(d)
                    for x, y in zip(row, copy):
                        c.cx(x, y)
                    words.append(copy)
            words.extend(t.new(d) for _ in range(half-len(data)))
        for i, j in _merge(tuple(range(half)), tuple(range(half, 2*half))):
            flag = t.greater(words[j], words[i])
            t.swap(flag, words[i], words[j])
        flags = t.survivors(words)
        t.pack(words, flags)
        for i, row in enumerate(dest):
            word = t.advance(words[i], flags[i], backward=True) if self.vertex else words[i]
            for x, y in zip(t.mask(flags[i], word), row):
                c.copy(x, y)
            if self.vertex:
                c.copy(flags[i], row[-1])
