"""Coherent signed gap logarithms for a packed Young cell, including cleanup."""
from array import array
from collections import Counter
from functools import cached_property, lru_cache

from attrs import frozen

from .. import gap_logs, normalized_masses as nm
from ..fast_log_masses import _log_entry
from ..stream_masses import _align, _rotate
from .boolean import BooleanBloq, Profile, Tape, chunks


@lru_cache(maxsize=65536)
def split(bound, w):
    """Address high bits minimizing unary indicators plus high row products."""
    a = bound.bit_length()
    return min((((1 << (a-h))+(1 << h)-2
                 + (w*((bound >> (a-h))+1) if h else 0)), h)
               for h in range(a))


def strategy(bound, w, e):
    a = bound.bit_length()
    direct = split(bound, w)[0]
    reduced = (bound-1)//2
    cost = split(reduced, w)[0] if reduced else 0
    return a*(1+a.bit_length())+e+cost < direct


@lru_cache(maxsize=16)
def _prefix(frac, w, odd):
    """Number of physical CNOT writes for the constant masks, by table length."""
    return array("Q", [0]), array("Q", [0])


def popcount(bound, frac, w, odd, negative):
    mask = (1 << w)-1
    positive, negated = _prefix(frac, w, odd)
    for i in range(len(positive)-1, bound+1):
        x = _log_entry(2*i+1 if odd else i, frac)
        positive.append(positive[-1]+(x & mask).bit_count())
        negated.append(negated[-1]+(-x & mask).bit_count())
    return (negated if negative else positive)[bound+1]


def read(c, address, bound, frac, w, odd, negative):
    if bound == 0:
        return c.allocate(w)
    _, h = split(bound, w)
    cut = bound.bit_length()-h
    low = gap_logs._unary(c, address[:cut])
    high = gap_logs._unary(c, address[cut:])
    rows = [c.allocate(w) for _ in range(1+(bound >> cut))]
    if c.ops is None:
        c.tally["cx"] += popcount(bound, frac, w, odd, negative)
    else:
        for i in range(bound+1):
            x = _log_entry(2*i+1 if odd else i, frac)
            if negative:
                x = -x
            for j, bit in enumerate(rows[i >> cut]):
                if x >> j & 1:
                    c.cx(low[i % len(low)], bit)
    if not h:
        return rows[0]
    result = c.allocate(w)
    for mark, row in zip(high, rows):
        for src, dst in zip(row, result, strict=True):
            c.ccx(mark, src, dst)
    return result


def term(c, gap, bound, frac, w, negative):
    e = w-frac
    if not strategy(bound, w, e):
        return read(c, gap, bound, frac, w, False, negative)
    # Compute trailing-zero count (zero for a masked gap), barrel-shift,
    # then discard the low 1 bit of a nonzero odd part.
    shift = c.allocate(len(gap).bit_length())
    empty = nm._one(c)
    for j, bit in enumerate(gap):
        nxt, = c.allocate(1)
        c.x(bit)
        c.ccx(bit, empty, nxt)
        c.x(bit)
        for i, dst in enumerate(shift):
            if j >> i & 1:
                c.cx(empty, dst)
                c.cx(nxt, dst)
        empty = nxt
    for i, flag in enumerate(shift):
        step = 1 << i
        gap = nm._mux(c, flag, gap[step:]+c.allocate(step), gap)
    reduced = (bound-1)//2
    word = read(c, gap[1:1+reduced.bit_length()], reduced, frac, w, True, negative)
    exponent = shift+c.allocate(e-len(shift))
    high, _ = (nm._sub if negative else nm._add)(c, word[frac:], exponent)
    return word[:frac]+high


def accumulate(c, left, right, on_left, on_right, sums, bound, frac, w, negative):
    a = bound.bit_length()
    diff, _ = nm._sub(c, right[:a], left[:a])
    live, = c.allocate(1)
    c.ccx(on_left, on_right, live)
    gap = c.allocate(a)
    for src, dst in zip(diff, gap):
        c.ccx(live, src, dst)
    word = term(c, gap, bound, frac, w, negative)
    return tuple(nm._add(c, old, word)[0] for old in sums)


@lru_cache(maxsize=131072)
def pair_profile(bound, frac, w, negative):
    # Whole private computation. Public input and running sum registers
    # already exist. No products are erased before their last use.
    t = Tape()
    a = bound.bit_length()
    left, right = t.allocate(a), t.allocate(a)
    flags = t.allocate(2)
    sums = (t.allocate(w), t.allocate(w))
    t.start = t.n
    accumulate(t, left, right, *flags, sums, bound, frac, w, negative)
    return t.profile


@lru_cache(maxsize=256)
def pairs(n, k):
    count = 2*k-1
    return Counter((gap_logs.gap_bound(n, i, count-1-j), (i-j) % 2 == 0)
                   for j in range(count) for i in range(j))


@frozen
class StarLogs(BooleanBloq):
    """XOR the K row and K-1 finite column logs into 'logs', low word first."""

    n: int
    k: int
    b: int

    @cached_property
    def layout(self):
        return gap_logs._layout(self.n, self.k, (2*self.n).bit_length(), self.b)

    @property
    def widths(self):
        layout, _ = self.layout
        return dict(nodes=layout.nodes*layout.d, active=self.k.bit_length(),
                    logs=layout.nodes*(self.b+layout.e))

    def write(self, c, nodes, active, logs, *, skip_pairs=False):
        layout, frac = self.layout
        k, w, out = self.k, frac+layout.e, self.b+layout.e
        coords, live, tags, shift = _align(c, layout, chunks(nodes, layout.d), active, self.n)
        sums = [nm._constant(c, 1 << (frac-self.b-1), w) for _ in coords]
        if not skip_pairs:
            order = nm._order(layout)
            for pos, j in enumerate(order):
                for start, i in enumerate(order[:pos]):
                    bound = gap_logs.gap_bound(self.n, start, layout.nodes-1-pos)
                    if bound >= 2:
                        sums[i], sums[j] = accumulate(
                            c, coords[i], coords[j], live[i], live[j],
                            (sums[i], sums[j]), bound, frac, w, (i < k) == (j < k))
        outputs = chunks(logs, out)
        for group in (range(k), range(k, layout.nodes)):
            if not group:
                continue
            bank = [sums[i][-out:] for i in group]
            bank.extend(c.allocate(out) for _ in range((1 << (len(group)-1).bit_length())-len(group)))
            for flag in (0, 1):
                if flag:
                    _rotate(c, bank, shift, backwards=True)
                for i, word in zip(group, bank):
                    for src, dst in zip(word, outputs[i], strict=True):
                        bit, = c.allocate(1)
                        c.ccx(tags[i][flag], src, bit)
                        c.copy(bit, dst)

    @cached_property
    def profile(self):
        layout, frac = self.layout
        c = Tape()
        inputs = {key: c.allocate(n) for key, n in self.widths.items()}
        c.start = c.n
        self.write(c, **inputs, skip_pairs=True)
        extra = sum((mult*pair_profile(bound, frac, frac+layout.e, sign)
                     for (bound, sign), mult in pairs(self.n, self.k).items() if bound >= 2),
                    Profile())
        return c.profile+extra
