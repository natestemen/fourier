"""Reversible star logs with two-ended pair ranks and bounded ANF tables.

Use the same fixed-point constants and translated, interlaced x,y node
format as StarLogs. The extra promise is the actual star geometry from
docs/qft/compiler/open-cell-cost.md. Generic interlacings are insufficient.
"""
from collections import Counter
from functools import cached_property, lru_cache

from attrs import frozen

from .. import gap_logs, normalized_masses as nm
from ..fast_log_masses import _log_entry
from ..stream_masses import _network_size, _rotate
from .boolean import Profile, Tape, chunks
from .logs import StarLogs


def gap_bound(n, left, right):
    """Maximal gap bound from the two ends of the live list (zero-based).

    Suppose a free y sites appear in descending order at rows i_j with
    lengths r_j=R[i_j]. Both S and R contain all rectangles i_j by r_j.
    The rows and lengths are strictly ordered, so the union takes at
    least T(a) = a(a+1)/2 boxes. Excess height i_j-i_(j-1)-1 costs
    >=a+1-j per unit, and excess length r_j-r_(j+1)-1 costs >=j per
    unit. These lower bounds add by expanding the area as products of
    row increments and column decrements around the unit staircase.

    For p=(right+1)//2, q=(left+1)//2 positive, bracket the endpoints
    by y_p and y_(a+1-q) from the top. Each unit of gap above the unit
    staircase span costs >=min(p,q) extra boxes. An x strictly inside
    the bracket reduces the span by one at its end. Thus the bound is
    2a-left-right + floor((n-T(a))/min(p,q)). It is nonincreasing from
    the smallest feasible a0=floor((left+right)/2)+1 since a0+1>=2min(p,q).
    At an outer x or where it is better, use the original rank-area
    bound. It only needs the left site's left rank and right site's right
    rank even when both sites have the same sign.
    """
    a = (left+right)//2+1
    slack = n-a*(a+1)//2
    if slack < 0:
        return 0
    prior = gap_logs.gap_bound(n, left, right)
    rank = (min(left, right)+1)//2
    return min(prior, 2*a-left-right+slack//rank) if rank else prior


@lru_cache(maxsize=256)
def histogram(n, k):
    """Pair sign parity is constant since the live list has odd length."""
    result = Counter()
    for left in range(k-1):
        for right in range(left, 2*k-2-left):
            bound = gap_bound(n, left, right)
            if bound >= 2:
                result[bound, (left+right) % 2 == 0] += 1 if left == right else 2
    return result


@lru_cache(maxsize=32768)
def split(bound, width):
    """Minimize temporary ANDs over low monomial table lengths."""
    best = (bound-bound.bit_length(), bound.bit_length())
    for cut in range(1, bound.bit_length()):
        length = 1 << cut
        high, last = divmod(bound, length)
        marks = length-1-cut+high-high.bit_length()
        select = (high-1)*min(length-1, width)+min(last, width)
        best = min(best, (marks+select, cut))
    return best


def choice(bound, width, e):
    a = bound.bit_length()
    direct = split(bound, width)[0]
    odd = split((bound-1)//2, width)[0]+a*(1+a.bit_length())+e
    return min(direct, odd), odd < direct


def monomials(c, address, last):
    """Compute the products indexed by subsets 1..last exactly once."""
    terms = [None]
    for mask in range(1, last+1):
        top = mask.bit_length()-1
        lower = mask-(1 << top)
        wire = address[top]
        if lower:
            wire, = c.allocate(1)
            c.ccx(terms[lower], address[top], wire)
        terms.append(wire)
    return terms


@lru_cache(maxsize=64)
def coefficients(a, frac, width, odd, negative):
    """Algebraic normal form via the Boolean subset transform, bitwise."""
    sign = -1 if negative else 1
    mask = (1 << width)-1
    data = [(sign*_log_entry(2*i+1 if odd else i, frac)) & mask for i in range(1 << a)]
    for j in range(a):
        bit = 1 << j
        for i in range(len(data)):
            if i & bit:
                data[i] ^= data[i-bit]
    # A subset larger than the bound can never be contained in the address.
    assert not data[0]
    return data


def read(c, address, bound, frac, width, odd, negative):
    """XOR the selected monomial coefficients into a clean result."""
    data = coefficients(bound.bit_length(), frac, width, odd, negative)
    _, cut = split(bound, width)
    m = 1 << cut
    low = monomials(c, address[:cut], min(m-1, bound))
    high = monomials(c, address[cut:], bound >> cut)
    result = c.allocate(width)

    def distribute(wire, word, mask):
        if c.ops is None:
            c.tally["cx"] += mask.bit_count()
        else:
            for i, dst in enumerate(word):
                if mask >> i & 1:
                    c.cx(wire, dst)

    for h, flag in enumerate(high):
        base = h*m
        last = min(m-1, bound-base)
        if h:
            distribute(flag, result, data[base])
        # A short row is cheaper to multiply before assembling the
        # word. For a long row, select all its low parities in parallel.
        row = c.allocate(width) if h and last > width else result
        for j in range(1, last+1):
            wire = low[j]
            if h and row is result:
                wire, = c.allocate(1)
                c.ccx(low[j], flag, wire)
            distribute(wire, row, data[base+j])
        if row is not result:
            for src, dst in zip(row, result, strict=True):
                c.ccx(flag, src, dst)
    return result


def term(c, gap, bound, frac, w, negative):
    e = w-frac
    if not choice(bound, w, e)[1]:
        return read(c, gap, bound, frac, w, False, negative)
    # The public log recurrence gives L(2x)=L(x)+2^frac for x>0.
    # Masked zero maps to odd part 1, exponent zero.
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


def accumulate(c, x, y, live, u, v, bound, frac, w, negative):
    a = bound.bit_length()
    difference = nm._sub(c, y[:a], x[:a])[0]
    gap = c.allocate(a)
    for src, dst in zip(difference, gap):
        c.ccx(live, src, dst)
    word = term(c, gap, bound, frac, w, negative)
    return nm._add(c, u, word)[0], nm._add(c, v, word)[0]


@lru_cache(maxsize=32768)
def pair_profile(bound, frac, w, negative):
    c = Tape()
    x, y = c.allocate(bound.bit_length()), c.allocate(bound.bit_length())
    live, = c.allocate(1)
    u, v = c.allocate(w), c.allocate(w)
    c.start = c.n
    accumulate(c, x, y, live, u, v, bound, frac, w, negative)
    return c.profile


@frozen
class LeanStar(StarLogs):
    """One read per pair of live endpoints indexed from opposite ends.

    The right bank is shifted so that right rank r always lands at
    position N-1-r. Its accumulators shift back before a single final
    addition and rounding. The circuit uses one XOR copy per log word.
    """
    def write(self, c, nodes, active, logs, *, skip_pairs=False):
        layout, frac = self.layout
        k, w, out = self.k, frac+layout.e, self.b+layout.e
        width = len(active)
        shift = nm._sub(c, nm._constant(c, k, width), active)[0]
        enabled = [nm._sub(c, active, nm._constant(c, a+1, width))[1] for a in range(1, k)]
        left = chunks(nodes, layout.d)

        def rotate(rows, bits, backwards):
            for group in (rows[:k], rows[k:]):
                if group:
                    group.extend(c.allocate(bits) for _ in range(
                        (1 << (len(group)-1).bit_length())-len(group)))
                    _rotate(c, group, shift, backwards=backwards)

        # A private copy avoids changing the left coordinates while
        # cyclically aligning the right bank.
        right = [c.allocate(layout.d) for _ in left]
        for x, y in zip(left, right, strict=True):
            for src, dst in zip(x, y, strict=True):
                c.cx(src, dst)
        rotate(right, layout.d, False)
        lo = [nm._constant(c, 1 << (frac-self.b-1), w) for _ in left]
        hi = [c.allocate(w) for _ in right]
        if not skip_pairs:
            order = nm._order(layout)
            for l, i in enumerate(order):
                for r in range(layout.nodes-1-l):
                    j = order[-1-r]
                    bound = gap_bound(self.n, l, r)
                    if bound >= 2:
                        lo[i], hi[j] = accumulate(c, left[i], right[j], enabled[(l+r)//2],
                                                  lo[i], hi[j], bound, frac, w, (l+r) % 2 == 0)
        rotate(hi, w, True)
        for a, b, result in zip(lo, hi, chunks(logs, out), strict=True):
            rounded = nm._add(c, a, b)[0][-out:]
            for src, dst in zip(rounded, result, strict=True):
                c.copy(src, dst)

    @cached_property
    def fixed(self):
        c = Tape()
        regs = {name: c.allocate(n) for name, n in self.widths.items()}
        c.start = c.n
        self.write(c, **regs, skip_pairs=True)
        return c.profile

    @cached_property
    def profile(self):
        layout, frac = self.layout
        extra = sum((mult*pair_profile(bound, frac, frac+layout.e, sign)
                     for (bound, sign), mult in histogram(self.n, self.k).items()), Profile())
        return self.fixed+extra


@lru_cache(maxsize=8192)
def star_cost(n, k, d, b):
    """Class count of LeanStar without materializing the log masks."""
    star = LeanStar(n, k, b)
    layout, frac = star.layout
    if d != layout.d:
        raise ValueError("unexpected coordinate width")
    w = frac+layout.e
    # One subtraction per enable and shift, two shifts of each bank,
    # and one addition per output before rounding.
    rotations = sum(_network_size(size) for size in (k, k-1) if size)
    total = k*k.bit_length()+(d+w)*rotations+layout.nodes*w
    for (bound, _), count in histogram(n, k).items():
        total += count*(choice(bound, w, layout.e)[0]+2*bound.bit_length()+2*w)
    return total
