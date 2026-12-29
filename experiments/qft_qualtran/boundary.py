"""Boundary primitives for the occupied-position layout."""
from functools import cached_property

from attrs import frozen
from qualtran.resource_counting import QubitCount

from .. import normalized_masses as nm
from ..shared_lookup_cost import _merge
from .boolean import BooleanBloq, Profile, chunks
from .frontier import Ops
from .walk import copy


def network(indices):
    if len(indices) > 1:
        half = len(indices)//2
        a, b = indices[:half], indices[half:]
        yield from network(a)
        yield from network(b)
        yield from _merge(a, b)


@frozen
class Greater(BooleanBloq):
    width: int

    @property
    def widths(self):
        return dict(left=self.width, right=self.width, flag=1)

    def write(self, c, left, right, flag):
        c.copy(Ops(c).greater(left, right), flag[0])


@frozen
class RecordSwap(BooleanBloq):
    width: int

    @property
    def widths(self):
        return dict(left=self.width, right=self.width, flag=1)

    def write(self, c, left, right, flag):
        for x, y in zip(left, right, strict=True):
            c.swap(flag[0], x, y)


@frozen
class SortedCopy(BooleanBloq):
    """XOR out a sorted copy. Include tie breakers in the record keys.

    All data movement is private until copy-out. Each controlled swap can
    retain one product per swapped bit until the inverse of that swap.
    """
    size: int
    width: int
    compact: bool = False

    def __attrs_post_init__(self):
        if self.size < 1 or self.size & (self.size-1) or self.width < 1:
            raise ValueError("expected power-of-two size and positive width")

    @property
    def widths(self):
        return dict(data=self.size*self.width, result=self.size*self.width)

    def write(self, c, data, result):
        t = Ops(c)
        rows = chunks(data, self.width)
        for i, j in network(tuple(range(self.size))):
            if self.compact:
                decision = c.allocate(1)
                c.invoke(Greater(self.width), rows[i], rows[j], decision)
                c.invoke(RecordSwap(self.width), rows[i], rows[j], decision)
            else:
                t.swap(t.greater(rows[i], rows[j]), rows[i], rows[j])
        copy(c, data, result)

    @property
    def pairs(self):
        levels = self.size.bit_length()-1
        return self.size*levels*(levels-1)//4+self.size-1

    @cached_property
    def profile(self):
        w = self.width
        if self.compact:
            return Profile(work=self.pairs, copies=w*self.size)
        return (self.pairs*Profile(work=w, x=2*w, cx=5*(w-1)+2*w, products=2*w)
                +Profile(copies=w*self.size))

    def build_call_graph(self, ssa):
        graph = self.profile.graph()
        if self.compact and self.pairs:
            graph[Greater(self.width)] = 2*self.pairs
            graph[RecordSwap(self.width)] = 2*self.pairs
        return graph

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QubitCount) and self.compact and self.pairs:
            # The comparison carries and the retained ANDs are reused serially.
            return super().my_static_costs(cost_key)+2*self.width
        return super().my_static_costs(cost_key)


@frozen
class ScanStep(BooleanBloq):
    """One segmented scan step. Add the local count to the masked prefix."""
    width: int

    @property
    def widths(self):
        return dict(prefix=self.width, same=1, value=self.width, out=self.width)

    def write(self, c, prefix, same, value, out):
        previous = Ops(c).mask(same[0], prefix)
        copy(c, nm._add(c, previous, value)[0], out)


@frozen
class MatchTransfer(BooleanBloq):
    """Gather or scatter a four-word quantum field using immutable identifiers."""
    s: int

    @property
    def widths(self):
        s = self.s
        return dict(key=3*s, query=3*s, live=1, source=4*s, target=4*s)

    def write(self, c, key, query, live, source, target):
        t = Ops(c)
        match = t.and2(live[0], t.equal(key, query))
        copy(c, t.mask(match, source), target)


@frozen
class PendingHit(BooleanBloq):
    """Bring one hit bit to the root, swap on entry, and restore the tree."""
    count: int

    @property
    def widths(self):
        return dict(address=max(1, (self.count-1).bit_length()), enter=1, hits=self.count, slot=1)

    def write(self, c, address, enter, hits, slot):
        layer = hits
        for bit in address:
            for x, y in zip(layer[::2], layer[1::2]):
                c.swap(bit, x, y)
            layer = layer[::2]
        before = tuple(c.middle)
        c.swap(enter[0], hits[0], slot[0])
        for _, args in reversed(before):
            c.swap(*args)

    @cached_property
    def profile(self):
        return Profile(swaps=2*self.count-1)
