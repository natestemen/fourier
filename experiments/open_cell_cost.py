"""Price open-cell encoding, routing, cleanup and wedges in Clifford+T.

The input frontier has a static full set of Maya toggles at every vertex.
No charge here for edge-to-frontier conversion, gradient preparation or
the walk between the wedges. See docs/qft/compiler/open-cell-cost.md.
"""

from dataclasses import dataclass, fields
from functools import lru_cache
from math import isqrt

if __package__:
    from .direct_clifford_cost import kickback_cost
    from .shared_lookup_cost import _merge_size, cell_histogram
else:
    from direct_clifford_cost import kickback_cost
    from shared_lookup_cost import _merge_size, cell_histogram


@dataclass(frozen=True)
class OpenCellCost:
    geometry: int
    shapes: int
    subsets: int
    wedges: int

    @property
    def total(self):
        return sum(vars(self).values())


def _switches(rows):
    return rows//2 * (rows.bit_length()-1)


def _pack(rows, width):
    """Forward stable compaction, rows a power of two, width includes live."""
    u = rows.bit_length()-1
    # Retain all prefix sums. The first u bits are the destinations.
    ranks = 17*(u+1)*rows
    switches = rows//2 * sum(50+17*(width+j) for j in range(u))
    return ranks+switches


def _wedge(k, p, b):
    """One antisymmetrizer. Price a public controlled angle at every bit."""
    if p == 1:
        return 0
    f, r, u = k.bit_length(), (k-1).bit_length(), (p-1).bit_length()
    digit = 2*24*f + u+3
    bit = 2*(20*u+50+2*(b+1)) + kickback_cost(b).total
    prepare = (p-1)*(digit+u*bit)
    pairs = p*(p-1)//2
    shift = pairs*(2*24*u+17*r)
    erase = pairs*2*(22*r+17*u) + (p-1)*(2*20*u+u)
    return prepare+shift+erase


@lru_cache(maxsize=65536)
def open_cell_cost(k, d, particles, angle_bits):
    """Two signed subset conversions and wedges for one star cell."""
    p, b = particles, angle_bits
    if (any(type(x) is not int or x < 1 for x in (k, d, p, b))
            or p > k):
        raise ValueError("positive widths and 1 <= particles <= capacity required")
    f, r = k.bit_length(), (k-1).bit_length()
    q = 1 << r
    a, m = 2*q, 4*q
    # Shape toggles occupy a rows. Two merged lists occupy m rows.
    compare = 39*(d+2)
    merge = m*(40*d+12)+_merge_size(a, a)*compare
    scan = m*(100*d+1000)
    free = m*(d+2)+_pack(m, d+2)+k*15*(d+1)
    geometry = 2*(merge+scan+2*free+k*20*f)

    # Extract the subset mask using a merged prefix parity scan. Go
    # backwards through the retained compaction to construct a shape.
    route = 17*_switches(m)
    joined = (m+a)*(d+2+100)+_merge_size(m, a)*(compare+17)
    extract = 2*(joined+20*m+route)+16*k
    build = 15*k+route+200*m+2*m*(d+1)+_pack(2*m, d+1)
    write = 2*k*(15*d+1)+15*k
    shapes = 2*(extract+2*build+write+3*k)

    # Occupancy mask <-> zero-padded list of distinct increasing ranks.
    prepare = 2*(q*(r+1)+_pack(q, r+1))+p*r+f
    clear = p*(2*(24*f+17*(q-1))+k)
    return OpenCellCost(geometry, shapes, 2*(prepare+clear), 2*_wedge(k, p, b))


def open_grid_cost(n, chunks, angle_bits):
    """Open-cell subtotal for the grouped root, including both wedges."""
    k, d = 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()
    rows = [(open_cell_cost(k, d, p, angle_bits), count)
            for p, count in cell_histogram(n, chunks).items()]
    return OpenCellCost(*(sum(getattr(row, field.name)*count for row, count in rows)
                          for field in fields(OpenCellCost)))


def stable_pack(live):
    """Reference switch schedule. Return original indices in output order."""
    n = len(live)
    if n == 0 or n & (n-1):
        raise ValueError("expected power-of-two capacity")
    rank, count = [], 0
    for flag in live:
        rank.append(count)
        count += bool(flag)
    order = list(range(n))
    h = 1
    while h < n:
        for base in range(0, n, 2*h):
            for i in range(base, base+h):
                x, y = order[i], order[i+h]
                if (live[x] and rank[x] & h) or (live[y] and not rank[y] & h):
                    order[i], order[i+h] = y, x
        h *= 2
    return order


def toggles(shape, n):
    """Encode a partition by the descending changes of its Maya word."""
    if n < 1 or any(x < 1 for x in shape) or sum(shape) > n or any(
            a < b for a, b in zip(shape, shape[1:])):
        raise ValueError("expected a partition of size at most n")
    points = set()
    for i in range(n):
        t = n-1-i+(shape[i] if i < len(shape) else 0)
        points.symmetric_difference_update((t, t-1))
    points.discard(-1)
    return tuple(sorted(points, reverse=True))


@dataclass(frozen=True)
class Event:
    site: int
    dx: int
    dy: int
    x: int
    y: int
    hx: int
    hy: int
    forced: int
    phase: int

    def free(self, peak):
        return self.x != self.y and bool(self.x if peak else self.y)


def _prefix(parities, t, toggle):
    parities[t & 1] ^= toggle
    return parities[t & 1]


def events(right, side):
    """Geometry from R,S toggles. One entry per distinct change site."""
    x_sites = {a+1 for a in side}
    if not len(side) % 2:
        x_sites.add(0)
    y_sites = set(right)
    x = y = forced = 0
    px, py, pf = [0, 0], [0, 0], [0, 0]
    out = []
    for t in sorted(x_sites | y_sites, reverse=True):
        dx, dy = int(t in x_sites), int(t in y_sites)
        x, y = x ^ dx, y ^ dy
        hx, hy = _prefix(px, t, dx), _prefix(py, t, dy)
        old, forced = forced, x*y*int(hx == hy)
        phase = _prefix(pf, t, old ^ forced)
        out.append(Event(t, dx, dy, x, y, hx, hy, forced, phase))
    return tuple(out)


def subset(geometry, middle, *, peak, hit=0):
    """Extract selected ranks and cofactor sign from the middle toggles."""
    prefix, j, mask, parity = [0, 0], 0, [], 0
    for e in geometry:
        while j < len(middle) and middle[j] >= e.site:
            _prefix(prefix, middle[j], 1)
            j += 1
        if e.free(peak):
            move = prefix[e.site & 1] ^ (e.hx ^ e.x if peak else e.hy)
            mask.append(move)
            parity ^= move & e.phase
    mask.reverse()
    if not peak:
        mask.append(hit)
    return tuple(i for i, bit in enumerate(mask) if bit), (-1)**parity


def restore(geometry, ranks, *, peak):
    """Return the canonical middle toggles and pending bit from a subset."""
    occupied = set(ranks)
    rank = sum(e.free(peak) for e in geometry)
    hit = int(not peak and rank in occupied)
    previous, marks = 0, set()
    for e in geometry:
        move = e.forced
        if e.free(peak):
            rank -= 1
            move = int(rank in occupied)
        change = move ^ previous
        previous = move
        if change ^ (0 if peak else e.dy):
            marks.symmetric_difference_update((e.site,))
        if e.site and change ^ (e.dx if peak else 0):
            marks.symmetric_difference_update((e.site-1,))
    return tuple(sorted(marks, reverse=True)), hit
