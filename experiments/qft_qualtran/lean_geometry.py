"""Per-pulse Maya cell work outside the star, walk and frontier.

BooleanBloqs use a retained AND tape with measured cleanup. The fast
counter at the end also includes explicit budgets for the two sets of
controlled rotations, the conversion bypasses and particle slicing.
See docs/qft/compiler/{open-cell-cost,packed-pulses}.md for the promises.
"""
from functools import lru_cache

from attrs import frozen
from qualtran import QUInt
from qualtran.bloqs import arithmetic as ar, basic_gates as bg

from ..shared_lookup_cost import _merge
from .boolean import BooleanBloq, chunks
from .frontier import Ops
from .particle import flags
from .resources import Schedule, retained
from .walk import copy


def _xor(t, *bits, flip=False):
    dst = t.bit()
    if flip:
        t.c.x(dst)
    for x in bits:
        t.c.cx(x, dst)
    return dst


def _decode(t, word, root=None):
    """One-hot vector, from low to high integer. A supplied root gates it."""
    if root is None:
        if not word:
            return t.constant(1, 1)
        layer = [_xor(t, word[-1], flip=True), word[-1]]
        word = word[:-1]
    else:
        layer = [root]
    for bit in reversed(word):
        nxt = []
        for x in layer:
            right = t.and2(x, bit)
            nxt.extend((_xor(t, x, right), right))
        layer = nxt
    return layer


def _switches(t, live, cap):
    """Compact by global rank modulo the segment size, without moving ranks.

    In a segment of size 2h let m count all live rows up to its midpoint.
    Incoming left ranks belong to [m-h,m), right ranks to [m,m+h). In
    residue j mod h the two possible ranks differ by h. Swap exactly if
    the right candidate m + ((j-m) mod h) has its h bit clear. Beyond cap,
    a residue cannot contain a live row in either half.
    """
    f = cap.bit_length()
    rank = [t.new(f)]
    for x in live:
        rank.append(t.advance(rank[-1], x))
    n, switches = len(live), []
    for level in range((n-1).bit_length()):
        h = 1 << level
        for i in range(0, n, 2*h):
            mid = rank[min(n, i+h)]
            controls = _decode(t, mid[:level])
            swap = mid[level] if level < f else t.bit()
            for j in range(min(h, cap)):
                swap = _xor(t, swap, controls[j])
                switches.append((swap, i+j, i+j+h))
    return rank[-1], switches


def _pack(t, live, cap, words, inverse=False):
    count, switches = _switches(t, live, cap)
    size = 1 << (len(live)-1).bit_length()
    rows = []
    for word in words:
        row = t.new(len(word))
        for x, y in zip(word, row):
            t.c.cx(x, y)
        rows.append(row)
    rows.extend(t.new(len(rows[0])) for _ in range(size-len(rows)))
    for flag, i, j in reversed(switches) if inverse else switches:
        t.swap(flag, rows[i], rows[j])
    return count, rows[:len(live) if inverse else cap]


@lru_cache(maxsize=16)
def _pairs(a, b):
    """Prune fixed padding holes from an odd-even merge. Relabel for free."""
    m, n = 1 << (a-1).bit_length(), 1 << (b-1).bit_length()
    order = [*range(a)] + [None]*(m-a) + [*range(a, a+b)] + [None]*(n-b)
    pairs = []
    for i, j in _merge(tuple(range(m)), tuple(range(m, m+n))):
        if order[i] is None:
            order[i], order[j] = order[j], order[i]
        elif order[j] is not None:
            pairs.append((order[i], order[j]))
    assert order[a+b:] == [None]*(m+n-a-b)
    return pairs, order[:a+b]


def _join(t, left, right):
    """Rows are (role, site..., active). At ties role one precedes zero."""
    # Only mutate private data, even with the results live across a walk.
    rows = []
    for src in left+right:
        row = t.new(len(src))
        for x, y in zip(src, row):
            t.c.cx(x, y)
        rows.append(row)
    pairs, order = _pairs(len(left), len(right))
    path = []
    for i, j in pairs:
        exchange = t.greater(rows[j], rows[i])
        t.swap(exchange, rows[i], rows[j])
        path.append((exchange, i, j))
    return [rows[i] for i in order], order, path


def _parity(t, prefix, odd, delta):
    """Accumulate toggles on both site parities and query H at this site."""
    high = t.and2(odd, delta)
    prefix[0] = _xor(t, prefix[0], high, delta)
    prefix[1] = _xor(t, prefix[1], high)
    return _xor(t, prefix[0], t.and2(odd, _xor(t, *prefix)))


# Raw record = site, active, group end, same as previous, dx, dy, forced,
# free X, free Y, H_X xor X, H_Y, H_F. See the subset and restore identities.
_FIELDS = 11


@frozen
class Neighbors(BooleanBloq):
    """Derive the immutable events and increasing, zero-padded star nodes."""
    k: int
    d: int

    @property
    def widths(self):
        k, d = self.k, self.d
        return dict(right=2*k*(d+1), side=2*k*(d+1), events=4*k*(d+_FIELDS),
                    nodes=(2*k-1)*d, active=k.bit_length())

    def write(self, c, right, side, events, nodes, active):
        t, k, d = Ops(c), self.k, self.d
        rows = chunks(side, d+1)
        sentinel = _xor(t, *(row[-1] for row in rows), flip=True)
        first = t.constant(1, 1)[0]
        xrows = []
        for row in rows:
            live = row[-1]
            insert = t.and2(sentinel, _xor(t, first, live))
            xrows.append(t.constant(1, 1)+t.advance(row[:-1], live)+(_xor(t, live, insert),))
            first = live
        yrows = [t.new(1)+row for row in chunks(right, d+1)]
        merged, _, _ = _join(t, xrows, yrows)
        ties = [t.bit()]+[t.and2(b[-1], t.equal(a[1:-1], b[1:-1]))
                          for a, b in zip(merged, merged[1:])]+[t.bit()]
        x, y, forced = t.new(3)
        px, py, pf = [list(t.new(2)) for _ in range(3)]
        free_x, free_y = [], []
        for i, dest in enumerate(chunks(events, d+_FIELDS)):
            role, *site, live = merged[i]
            valid = _xor(t, live, ties[i+1])
            # At a double change both toggle. Process only the second row.
            single = _xor(t, valid, ties[i])
            sx = t.and2(single, role)
            dx, dy = _xor(t, sx, ties[i]), _xor(t, valid, sx)
            x, y = _xor(t, x, dx), _xor(t, y, dy)
            hx = _parity(t, px, site[0], dx)
            hy = _parity(t, py, site[0], dy)
            new = t.and2(t.and2(x, y), _xor(t, hx, hy, flip=True))
            phase = _parity(t, pf, site[0], _xor(t, forced, new))
            forced = new
            free = t.and2(valid, _xor(t, x, y))
            fx = t.and2(free, x)
            fy = _xor(t, free, fx)
            free_x.append(fx)
            free_y.append(fy)
            copy(c, (*site, live, valid, ties[i], dx, dy, forced, fx, fy,
                     _xor(t, hx, x), hy, phase), dest)
        for flags, dest in ((free_x, nodes[:k*d]), (free_y, nodes[k*d:])):
            labels = [row[1:-1]+(flag,) for row, flag in zip(merged, flags)]
            total, packed = _pack(t, flags[::-1], k, labels[::-1])
            for row, word in zip(packed, chunks(dest, d)):
                copy(c, t.mask(row[-1], row[:-1]), word)
            if flags is free_x:
                copy(c, total, active)


@frozen
class Extract(BooleanBloq):
    """XOR the signed subset given a canonical middle shape and hit bit.

    The sign target can be |->. Valley hits occupy rank #finite Y.
    """
    k: int
    d: int
    peak: bool

    @property
    def widths(self):
        k, d = self.k, self.d
        return dict(events=4*k*(d+_FIELDS), middle=2*k*(d+1), hit=1, mask=k, sign=1)

    def write(self, c, events, middle, hit, mask, sign):
        t, k, d = Ops(c), self.k, self.d
        rows = chunks(events, d+_FIELDS)
        queries = [t.new(1)+r[:d+1] for r in rows]
        marks = [t.constant(1, 1)+r for r in chunks(middle, d+1)]
        merged, order, path = _join(t, queries, marks)
        answers = [None]*len(order)
        prefix = list(t.new(2))
        for i, row in zip(order, merged):
            answers[i] = (_parity(t, prefix, row[1], t.and2(row[0], row[-1])),)
        for flag, i, j in reversed(path):
            t.swap(flag, answers[i], answers[j])
        flags, selected = [], []
        for row, (answer,) in zip(rows, answers):
            free = row[d+6] if self.peak else row[d+7]
            offset = row[d+8] if self.peak else row[d+9]
            move = t.and2(free, _xor(t, offset, answer))
            c.copy(t.and2(move, row[-1]), sign[0])
            flags.append(free)
            selected.append((move,))
        total, packed = _pack(t, flags[::-1], k, selected[::-1])
        for (move,), bit in zip(packed, mask):
            c.copy(move, bit)
        if not self.peak:
            copy(c, _decode(t, total, hit[0])[:k], mask)


@frozen
class Restore(BooleanBloq):
    """XOR middle shape and hit back out of the subset."""
    k: int
    d: int
    peak: bool

    @property
    def widths(self):
        k, d = self.k, self.d
        return dict(events=4*k*(d+_FIELDS), mask=k, middle=2*k*(d+1), hit=1)

    def write(self, c, events, mask, middle, hit):
        t, k, d = Ops(c), self.k, self.d
        rows = chunks(events, d+_FIELDS)
        flags = [row[d+6] if self.peak else row[d+7] for row in rows]
        total, selected = _pack(t, flags[::-1], k, [(x,) for x in mask], inverse=True)
        if not self.peak:
            for x, y in zip(_decode(t, total), mask):
                c.copy(t.and2(x, y), hit[0])
        prev = t.bit()
        base, shifted = [], []
        for row, flag, (bit,) in zip(rows, flags, reversed(selected)):
            _, valid, _, dx, dy, forced = row[d:d+6]
            move = _xor(t, forced, t.and2(flag, bit))
            change = t.and2(valid, _xor(t, prev, move))
            prev = _xor(t, prev, change)
            base.append(change if self.peak else _xor(t, change, dy))
            down = _xor(t, change, dx) if self.peak else change
            shifted.append(t.and2(t.nonzero(row[:d]), down))
        # Anchor the base at the first row of a tie, shifted at the last.
        # The two marks of a collision then always come from adjacent rows.
        for i in range(1, len(rows)):
            carry = t.and2(rows[i][d+2], base[i])
            base[i-1] = _xor(t, base[i-1], carry)
            base[i] = _xor(t, base[i], carry)
        words, live = [], []
        one = t.constant(1, 1)[0]
        for i, row in enumerate(rows):
            site = row[:d]
            down = t.advance(site, one, backward=True)
            if i+1 < len(rows):
                nxt = rows[i+1]
                collision = t.and2(shifted[i], t.and2(nxt[d], t.equal(down, nxt[:d])))
                base[i+1] = _xor(t, base[i+1], collision)
                shifted[i] = _xor(t, shifted[i], collision)
            words.extend((site+(base[i],), down+(shifted[i],)))
            live.extend((base[i], shifted[i]))
        _, packed = _pack(t, live, 2*k, words)
        for row, target in zip(packed, chunks(middle, d+1)):
            copy(c, t.mask(row[-1], row[:-1])+(row[-1],), target)


@frozen
class Subset(BooleanBloq):
    """List the selected ranks and degree, or XOR the mask from the list."""
    k: int
    expand: bool = False

    @property
    def widths(self):
        return dict(mask=self.k, ranks=self.k*(self.k-1).bit_length(), degree=self.k.bit_length())

    def write(self, c, mask, ranks, degree):
        t, k = Ops(c), self.k
        r = (k-1).bit_length()
        if self.expand:
            for i, rank in enumerate(chunks(ranks, r)):
                valid = t.greater(degree, t.constant(i, len(degree)))
                copy(c, _decode(t, rank, valid)[:k], mask)
        else:
            records = [tuple(x if i >> j & 1 else t.bit() for j in range(r))
                       for i, x in enumerate(mask)]
            count, packed = _pack(t, mask, k, records)
            copy(c, count, degree)
            for row, target in zip(packed, chunks(ranks, r)):
                copy(c, row, target)


def _popcount(t, column):
    """Full/half adders. Every two inputs pay for one carry in this column."""
    result = []
    while column:
        carries = []
        partial = column[-1] if len(column) % 2 else t.bit()
        for a, b in zip(column[::2], column[1::2]):
            product = t.and2(_xor(t, a, partial), _xor(t, b, partial))
            carries.append(_xor(t, partial, product))
            partial = _xor(t, a, b, partial)
        result.append(partial)
        column = carries
    return tuple(result)


@frozen
class WedgeDigits(BooleanBloq):
    """Digit-controlled label sweeps or recovery of the permutation digits."""
    k: int
    recover: bool = False

    @property
    def widths(self):
        k, r = self.k, (self.k-1).bit_length()
        return dict(ranks=k*r, degree=k.bit_length(), digits=(k-1)*r)

    def write(self, c, ranks, degree, digits):
        t, r = Ops(c), (self.k-1).bit_length()
        labels = chunks(ranks, r)
        for i, digit in reversed(list(enumerate(chunks(digits, r), 1))):
            width = i.bit_length()
            if self.recover:
                count = _popcount(t, [t.greater(labels[i], y) for y in labels[:i]])
                active = t.greater(degree, t.constant(i, len(degree)))
                for j, bit in enumerate(count):
                    fixed = bool(i >> j & 1)
                    live = t.and2(active, _xor(t, bit, flip=fixed))
                    c.copy(_xor(t, live, flip=fixed), digit[j])
            else:
                shift = t.bit()
                for j, at in enumerate(_decode(t, digit[:width])[:i]):
                    shift = _xor(t, shift, at)
                    for x, y in zip(labels[j], labels[j+1]):
                        c.swap(shift, x, y)


def _pack_cost(n, cap, width):
    """Prefix advances, one-hot trees and the payload switches in _pack."""
    f = cap.bit_length()
    total = n*f
    for j in range((n-1).bit_length()):
        h = 1 << j
        segments = (n+2*h-1)//(2*h)
        total += segments*(max(0, min(h, 1 << f)-2)+width*min(h, cap))
    return total


@lru_cache(maxsize=8192)
def boolean_costs(k, d):
    """Temporary ANDs plus mutable swaps. Order mirrors the BooleanBloqs."""
    a, m, f, r = 2*k, 4*k, k.bit_length(), (k-1).bit_length()
    # A key comparison and private conditional exchange both use d+2 ANDs.
    # The middle join also reverses the permutation on a one-bit answer.
    scan = (a*(d+1)+len(_pairs(a, a)[0])*2*(d+2)+(m-1)*d+11*m
            +2*_pack_cost(m, k, d+1)+(2*k-1)*d)
    extract = len(_pairs(m, a)[0])*(2*d+5)+3*(m+a)+2*m+_pack_cost(m, k, 1)
    restore = (_pack_cost(m, k, 1)+(2*d+2)*m+(m-1)*(d+2)
               +_pack_cost(2*m, a, d+1)+a*d)
    subset = _pack_cost(k, k, r)+k*(f+(1 << r)-1)
    digits = 0
    for i in range(1, k):
        u = i.bit_length()
        # One-hot thresholds. i swaps and comparisons of width r. Each
        # popcount emits floor(i/2) + floor(i/4) + ... carries.
        digits += (1 << u)-2+2*i*r+i-i.bit_count()+f+u
    return dict(neighbors=scan, extract=2*extract+(1 << f)-1,
                restore=2*restore+(1 << f)-2+k, subsets=2*subset, digits=2*digits)


def geometry_breakdown(n, k, d, b, *, shared=True):
    """One pulse at full public capacity. Supply shared=False for three scans."""
    if any(type(x) is not int or x < 1 for x in (n, k, d, b)) or k < 2:
        raise ValueError("positive sizes and a cell capacity of at least two required")
    parts = boolean_costs(k, d).copy()
    s, f, r = n.bit_length()+2, k.bit_length(), (k-1).bit_length()
    vertex = 2*k*(d+1)
    if shared:
        # Both neighbors stay intact across entry, walk, exit. Supply each
        # conversion with the empty-cell event constants when disabled.
        source = 4*k*(d+_FIELDS)
    else:
        source = 2*vertex
        parts["neighbors"] *= 3
    # Each conversion swaps its inputs and outputs in and back. This
    # overcharges read-only event/vertex masks and one-way transfers.
    parts["bypass"] = 4*(source+vertex+1+f+k*r)
    # For each real rank, test its block address, combine with the pulse
    # enable, compare degree and form a slot enable. Allow both directions
    # separately and swap each rank into and out of the walk window.
    parts["slicing"] = 2*k*(2*s+f+2+r)
    # Prepare D_i at u=bit_length(i). A single active comparison per i
    # starts a chain of u prefix ANDs testing equality to the public i.
    # Active and boundary flags linearly select the two public angle words.
    # Sign in the Y basis: complement the selected angle on one branch,
    # increment by the sign bit (b+2 retained ANDs), add to the gradient
    # with Qualtran Add(QUInt(b+2)) (b+1 ANDs), then erase. Sign phases
    # and inactive digit writes only need Clifford gates.
    parts["rotations"] = 2*sum(f+i.bit_length()*(2*b+4) for i in range(1, k))
    return parts


@lru_cache(maxsize=8192)
def geometry_cost(n, k, d, b, *, shared=True):
    """Toffoli-class total, including wedges, excluding logs and walk."""
    return sum(geometry_breakdown(n, k, d, b, shared=shared).values())


@frozen
class LeanGeometry(Schedule):
    """Per-pulse class count, omitting Cliffords in the analytical budgets.

    The second wedge runs in reverse. We use the same primitive prices for
    both directions, recomputing temporary products before their cleanup.
    """
    n: int
    k: int
    d: int
    b: int
    shared: bool = True

    @property
    def widths(self):
        return dict(vertices=6*self.k*(self.d+1), gradient=self.b+2,
                    offset=2*(self.n.bit_length()+2), hit=1,
                    ranks=self.k*(self.k-1).bit_length(), degree=self.k.bit_length())

    def operations(self):
        k, d, b = self.k, self.d, self.b
        r, f = (k-1).bit_length(), k.bit_length()
        yield from retained(Neighbors(k, d), 1 if self.shared else 3)
        for peak in (False, True):
            yield Extract(k, d, peak), 1
            yield Restore(k, d, peak), 1
        for inverse in (False, True):
            yield Subset(k, inverse), 2
            yield WedgeDigits(k, inverse), 2

        parts = geometry_breakdown(self.n, k, d, b, shared=self.shared)
        yield bg.TwoBitCSwap(), parts["bypass"]+2*k*r
        yield from flags(parts["slicing"]-2*k*r)
        kicks = 2*sum(i.bit_length() for i in range(1, k))
        yield from flags(2*(k-1)*f+kicks*(b+3))
        yield ar.Add(QUInt(b+2)), kicks
