"""Mutable vertex access using a tree over public clock intervals.

For each cell the center is column-row in packed_pulses.program. Within
one vertical line this stays still or decreases by one. In region 1 every
line starts at h+j, and live j are consecutive. In region 2 read time
backwards and negate centers: the new lines start at -(j+1), again
increasing by one. This reversal is for the proof only. Idle suffix
clocks repeat the last center (use 1 on the all-empty branch).

In any L-clock interval the first, possibly partial, line of f clocks
covers at most f+2 consecutive vertices including neighbors. For the
remaining g clocks there are a new lines, whose starts span a-1.
Excursions within lines cost at most g-a. Thus these vertices fit in
g+2 consecutive locations. A length-u interval meets at most
2+floor((u-2)/p) aligned pages of p vertices. The two intervals
therefore use at most 4+floor(L/p) pages, also at most L+4
individual vertices. No coherent RAM primitive is required.
"""
from functools import cached_property, lru_cache

from attrs import frozen

from .boolean import BooleanBloq, Profile, chunks
from .frontier import Ops
from .paper import ArithmeticAllowance
from .resources import Schedule


def pad(n):
    return 1 << (max(1, n)-1).bit_length()


@frozen
class Compact(BooleanBloq):
    """Stable live prefix, all payloads retained. Invert on changed payloads."""
    size: int
    width: int
    inverse: bool = False

    def __attrs_post_init__(self):
        if pad(self.size) != self.size or self.width < 1:
            raise ValueError("need a power of two and positive width")

    @property
    def widths(self):
        return dict(mask=self.size, data=self.size*self.width)

    def adjoint(self):
        return Compact(self.size, self.width, not self.inverse)

    def write(self, c, mask, data):
        # Compute switch decisions on copies of the flags and ranks only.
        t = Ops(c)
        flags = t.new(self.size)
        for x, y in zip(mask, flags):
            c.cx(x, y)
        words = chunks(data, self.width)
        count = t.new(self.size.bit_length())
        ranks = []
        for flag in flags:
            ranks.append(count[:-1])
            count = t.advance(count, flag)
        for bit in range(self.size.bit_length()-1):
            h = 1 << bit
            for start in range(0, self.size, 2*h):
                for i in range(start, start+h):
                    j = i+h
                    left = t.and2(flags[i], ranks[i][bit])
                    c.x(ranks[j][bit])
                    right = t.and2(flags[j], ranks[j][bit])
                    c.x(ranks[j][bit])
                    take = t.and2(left, right)
                    c.cx(left, take)
                    c.cx(right, take)
                    t.swap(take, (flags[i],)+ranks[i][bit+1:], (flags[j],)+ranks[j][bit+1:])
                    for x, y in zip(words[i], words[j], strict=True):
                        c.swap(take, x, y)
        if self.inverse:
            c.middle.reverse()

    @cached_property
    def profile(self):
        n, w = self.size, self.width
        r = n.bit_length()-1
        pairs = n*r//2
        bits = n*r*(r+1)//4
        return Profile(work=n+(r+1)*(2*n+1)+3*pairs, x=2*pairs,
                       cx=n+2*n*(r+1)+2*pairs+2*bits,
                       products=n*(r+1)+3*pairs+bits, swaps=pairs*w)


def page(length):
    return max(1, length//4)


def capacity(n, length):
    p = page(length)
    return min(3*length, length+4, 4+length//p, (2*n)//p+1)


def height(n, ticks):
    # At the root, include *all* pages, even if none are requested.
    return pad(max(ticks, 2*n+1))


def descent(n, length):
    """Number and width in vertices of the subpages available to this child."""
    p = page(length)
    return pad(capacity(n, 2*length)*page(2*length)//p), p


def trace(n, centers, update):
    """Small basis-state implementation of both routing directions.

    update(t, triple) returns a new triple. The public schedule always
    routes the complete pages and never duplicates payloads. Ignore
    inactive slots even when they hold a different branch's live data.
    """
    from itertools import chain
    data = list(range(2*n+1))
    if not centers:
        return data

    def visit(start, length, bank):
        end = min(len(centers), start+length)
        if length == 1:
            mid = centers[start]
            keys = (mid-1, mid, mid+1)
            bank.update(zip(keys, update(start, tuple(bank[i] for i in keys)), strict=True))
            return
        size, p = descent(n, length//2)
        for first in range(start, end, length//2):
            part = centers[first:min(end, first+length//2)]
            pages = sorted({(m+i)//p for m in part for i in (-1, 0, 1)})
            assert len(pages) <= capacity(n, length//2) <= size
            ids = chain.from_iterable(range(j*p, min((j+1)*p, 2*n+1)) for j in pages)
            child = {i: bank.pop(i) for i in ids}
            visit(first, length//2, child)
            bank.update(child)

    bank = dict(enumerate(data))
    visit(0, height(n, len(centers)), bank)
    return [bank[i] for i in data]


@lru_cache(maxsize=1024)
def levels(n, ticks):
    level = 1
    rows = []
    while level < height(n, ticks):
        size, p = descent(n, level)
        # Child page lists are sorted and unique. Merge the two siblings
        # (<=16 IDs), remove duplicates after shifting to parent page IDs
        # and compact. Mark each parent subpage by all-pairs comparison
        # against the child list. Work is a function of immutable commands.
        # Per parent use an odd-even merge padded to 16 (<=25 comparisons
        # of d+1 bits, including swaps), 16 neighbor tests, and 32 compact
        # switches plus 16 rank increments. Budget a whole merge per child,
        # including leaf +/-1 and validity bits. Both costs use private ANDs.
        d = (2*n+1).bit_length()+1
        child = capacity(n, level)
        assert size <= 16 and child <= 8
        controls = 160*d+400+size*child*(d+2)
        rows.append(((ticks+level-1)//level, size, p, controls))
        level *= 2
    return tuple(rows)


@frozen
class PageRoute(Schedule):
    n: int
    ticks: int
    vertex: int

    @property
    def widths(self):
        return dict(centers=self.ticks*(2*self.n+1).bit_length(),
                    vertices=self.vertex*(2*self.n+1))

    def operations(self):
        for count, size, p, controls in levels(self.n, self.ticks):
            yield ArithmeticAllowance("page IDs and masks", controls), count
            gate = Compact(size, p*self.vertex)
            yield gate, count
            yield gate.adjoint(), count



@frozen
class OrderedCopy(BooleanBloq):
    """As in boundary.SortedCopy with a fixed key in the low bits."""
    size: int
    width: int
    key: int

    def __attrs_post_init__(self):
        if not 0 < self.key <= self.width or pad(self.size) != self.size:
            raise ValueError("bad sorting dimensions")

    @property
    def widths(self):
        return dict(data=self.size*self.width, result=self.size*self.width)

    def write(self, c, data, result):
        from .boundary import network
        t = Ops(c)
        rows = chunks(data, self.width)
        for i, j in network(tuple(range(self.size))):
            decision = t.greater(rows[i][:self.key], rows[j][:self.key])
            t.swap(decision, rows[i], rows[j])
        for x, y in zip(data, result, strict=True):
            c.copy(x, y)

    @cached_property
    def profile(self):
        levels = self.size.bit_length()-1
        pairs = self.size*levels*(levels-1)//4+self.size-1
        k, w = self.key, self.width
        return (pairs*Profile(work=k, x=2*k, cx=5*(k-1)+2*w, products=k+w)
                +Profile(copies=w*self.size))


def passes(records, s, count):
    """Old eight groups, same 16 words and 20 two-word scans per pass.

    Up to two run names (4s), type/live flags (s), and a public original
    position (up to 2s) plus one s-bit local index suffice as sort keys.
    Reverse permutation of propagated answers uses a separate pass.
    """
    from .boundary import ScanStep
    from .resources import retained
    size = pad(records)
    yield from retained(OrderedCopy(size, 16*s, 8*s), count)
    yield from retained(ScanStep(2*s), 20*count*size)


@frozen
class MapPositions(Schedule):
    n: int
    steps: int
    cells: int

    @property
    def widths(self):
        return dict(slots=4*self.steps*(self.n.bit_length()+2), hits=self.cells)

    def operations(self):
        n, s = self.n, self.n.bit_length()+2
        # Here n is exactly chunks*width. Run generation joins <=3n
        # descriptors to <=2n positions. After filtering, all joins fit
        # 2n positions + two n-pair lists + two n auxiliary lists.
        yield from passes(6*n, s, 512)

        # Replace every all-pairs slot scan. On saved length flags, compact
        # padded words in run order, map their <=2n live prefix as above
        # and reverse. Sum capacities before padding by allocating a common
        # bank of steps slots. Four boundaries, two descriptions each.
        for slots, width, count in ((self.steps, 4*s, 8), (self.cells, 2*s, 4)):
            compactor = Compact(pad(slots), width)
            yield compactor, count
            yield compactor.adjoint(), count
        # To encode hits, compact public ordinals by the hit string into
        # <=n records. To clear them, join occupied ordinals back to *all*
        # public hit positions, sort back by address, and XOR out the flags.
        # Pay both descriptions in both regions, including the inverse.
        yield from passes(self.cells+n, s, 8)
        yield ArithmeticAllowance("rank and validity flags", 256*s*(self.steps+self.cells)), 1


def tape_passes(n, cells, ticks):
    """Rows of (padded length, pass count) for the immutable command list."""
    return ((pad(n+cells), 4), (pad(cells+ticks), 2))


@frozen
class Commands(Schedule):
    n: int
    k: int
    q: int
    cells: int
    ticks: int
    second: bool

    @property
    def widths(self):
        s = self.n.bit_length()+2
        return dict(runs=6*s*self.n, commands=12*s*self.ticks)

    def operations(self):
        from .decoder import Directory
        from .resources import retained
        n, s = self.n, self.n.bit_length()+2
        yield from retained(Directory(s, n, self.k, self.q, n+1, self.second), 1)
        # 1. Join nonempty V records by first hit ordinal to 0..cells-1.
        # Carry (j,a,first,blocks,length) forward to each hit, restoring
        # public order. Row i=a+hit-first. Ignore the suffix via the total.
        # 2. Join H records by i to attach blocks and length, restore order,
        # prefix-sum min(blocks_H,blocks_V) to find each cell's first tick.
        # 3. Carry forward cell records at their first tick to 0..ticks-1,
        # restore order. Compute first, last, offset, hit and column-row.
        # Past the total, keep repeating the last center with enable zero.
        # Each join has one sort/scan out, one back. Sources never change.
        for size, count in tape_passes(n, self.cells, self.ticks):
            yield from passes(size, s, count)
        # Keep the previous scalar and slice elementary budget rounded up
        # at the inherited conversion, including offset by public q.
        yield ArithmeticAllowance("scalar and slice", (10000*s*s+14)//15), self.ticks
