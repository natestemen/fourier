"""Signed binary logarithms of star residue squares, without division.

Each unordered pair makes one public constant lookup and contributes the
same signed word to both endpoints. Keep all Boolean histories through the
read-only launches. The counter includes the physical adjoint.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

from . import normalized_masses as nm
from .fast_log_masses import _log_entry
from .shared_lookup_cost import GateCount
from .stream_masses import _align, _alignment, _limit, _rotate


@dataclass(frozen=True)
class Lookup:
    high: int
    group: int
    gates: GateCount
    space: int


def _unary_cost(bits):
    size = 1 << bits
    return GateCount(1, size-1, size-1)


def _unary(c, address):
    marks = [nm._one(c)]
    for bit in address:
        right = c.allocate(len(marks))
        for source, target in zip(marks, right):
            c.ccx(source, bit, target)
            c.cx(target, source)
        marks.extend(right)
    return marks


def _ceil(a, b):
    return (a+b-1)//b


@lru_cache(maxsize=131072)
def lookup(bound, width, relative=False):
    """Select a public split and a group size for inputs in [0,bound]."""
    if bound < 1 or width < 1:
        raise ValueError("positive bound and output width required")
    a = bound.bit_length()
    best = None
    for h in range(a):
        m = 1 << (a-h)
        full, tail = divmod(bound+1, m)
        rows = full+bool(tail)
        dec = _unary_cost(a-h)+_unary_cost(h)
        for g in range(1, min(m, 10)+1):
            whole, last = divmod(m, g)
            # Gray walks over every nonsingleton parity of each group.
            gray = whole*((1 << g)-g-1)+(1 << last)-last-1
            writes = width*(full*_ceil(m, g)+_ceil(tail, g))
            select = rows*width if h else 0
            gates = dec+GateCount(0, gray+writes, select)
            price = gates.relative_total if relative else gates.total
            if best is None or price < best[0]:
                space = m+(1 << h)+rows*width+bool(h)*width
                best = price, Lookup(h, g, gates, space)
    return best[1]


def read_log(c, address, bound, frac, width, negative=False, relative=False):
    """Read +/- floor-like log2 at frac fractional bits. Zero on gaps 0 and 1."""
    sign = -1 if negative else 1
    return read_constants(c, address, bound, width,
                          lambda z: sign*_log_entry(z, frac), relative)


def read_constants(c, address, bound, width, value, relative=False):
    """Write a public function by visiting parities of low indicators."""
    if len(address) != bound.bit_length():
        raise ValueError("unexpected gap width")
    strategy = lookup(bound, width, relative)
    cut = len(address)-strategy.high
    low = _unary(c, address[:cut])
    high = _unary(c, address[cut:])
    m = len(low)
    out = [c.allocate(width) for _ in range(_ceil(bound+1, m))]
    for start in range(0, m, strategy.group):
        group = low[start:start+strategy.group]
        outputs = [[] for _ in range(1 << len(group))]
        for j, word in enumerate(out):
            base = j*m+start
            if base > bound:
                break
            entries = [value(z)
                       for z in range(base, min(base+len(group), bound+1))]
            for bit, target in enumerate(word):
                mask = sum(((v >> bit) & 1) << t for t, v in enumerate(entries))
                if mask:
                    outputs[mask].append(target)
        # Process largest set index first. Lower indicators are still
        # original when used to update the current indicator in place.
        for top in reversed(range(len(group))):
            prev = 0
            for i in range(1 << top):
                gray = i ^ (i >> 1)
                if i:
                    c.cx(group[(gray ^ prev).bit_length()-1], group[top])
                for target in outputs[(1 << top) | gray]:
                    c.cx(group[top], target)
                prev = gray
    if not strategy.high:
        return out[0]
    result = c.allocate(width)
    for mark, word in zip(high, out):
        for src, dst in zip(word, result):
            c.ccx(mark, src, dst)
    return result


def _layout(n, k, d, b):
    L = nm.Layout(k, d, b)
    if n < 1 or 2*n >= 1 << d or k > n+1:
        raise ValueError("invalid area or layout")
    return L, b+(L.nodes-1).bit_length()+3


def gap_bound(n, left, right):
    """Indices counted from their respective outer ends after sign alignment."""
    lo, hi = _limit(n, left), _limit(n, right)
    q, p = (left+1)//2, (right+1)//2
    if not p*q:
        return lo+hi
    # Opposite signs force p long rows and q tall columns in the SAME
    # diagram. Subtract at most pq twice-counted boxes.
    occupied = (3*p*p-p+3*q*q-q)//2-p*q
    opposite = (n-occupied)//min(p, q)
    return min(lo+hi, max(lo, hi, opposite))


def logs(n, k, d, b, x, y, active):
    """Two concatenated lists of signed integers, scaled by 2^b."""
    L, f = _layout(n, k, d, b)
    if len(x) != k or len(y) != k-1 or not 0 <= active <= k:
        raise ValueError("bad lists or active count")
    nodes = tuple(x)+tuple(y)
    order = [i for i in nm._order(L) if nm._index(L, i) < active]
    if any(not 0 <= nodes[i] <= 2*n for i in order):
        raise ValueError("bad translated node")
    values = [1 << (f-b-1)]*L.nodes
    for pos, j in enumerate(order):
        value = nodes[j]-n
        if abs(value) > _limit(n, pos if value < 0 else len(order)-1-pos):
            raise ValueError("rank-area promise violated")
        for t, i in enumerate(order[:pos]):
            gap = nodes[j]-nodes[i]
            if gap <= 0:
                raise ValueError("strict interlacing required")
            if gap > gap_bound(n, t, len(order)-1-pos):
                raise ValueError("joint area promise violated")
            term = _log_entry(gap, f)
            if (i < k) == (j < k):
                term = -term
            values[i] += term
            values[j] += term
    return tuple(v >> (f-b) for v in values)


@dataclass(frozen=True)
class Table:
    gates: GateCount
    space: int

    @property
    def total(self):
        return self.gates.total


@lru_cache(maxsize=512)
def _histogram(n, count):
    return Counter(gap_bound(n, i, count-1-j)
                   for j in range(count) for i in range(j))


@lru_cache(maxsize=512)
def plan(n, k, d, b, *, relative=False):
    """Fresh wires and full compute/use/adjoint price, exclusive of use."""
    L, f = _layout(n, k, d, b)
    w, u = f+L.e, b+L.e
    # _alignment includes inverse rotation of mass words. Adjust that
    # field by substituting the shorter log width in the layout.
    geo = SimpleNamespace(nodes=L.nodes, k=k, d=d, star=True, mass=u)
    price, space = _alignment(geo, n, False)
    price += GateCount(L.nodes)
    space += L.nodes*w
    for bound, count in _histogram(n, L.nodes).items():
        if bound < 2:
            continue
        a = bound.bit_length()
        read = lookup(bound, w, relative)
        price += count*(nm._sub_cost(a)+GateCount(ccx=a+1)+read.gates+2*nm._add_cost(w))
        space += count*(4*a+3+read.space+2*(2*w+1))
    return Table(2*price, space)


def build(c, n, k, d, b, x, y, active, *, relative=False):
    """Literal X/CX/CCX log table, valid on the translated area promise."""
    L, f = _layout(n, k, d, b)
    if (len(x) != k or len(y) != k-1 or len(active) != k.bit_length()
            or any(len(t) != d for t in tuple(x)+tuple(y))):
        raise ValueError("invalid input wire layout")
    w, u = f+L.e, b+L.e
    aligned, enabled, tags, shift = _align(c, L, tuple(x)+tuple(y), active, n)
    words = [nm._constant(c, 1 << (f-b-1), w) for _ in range(L.nodes)]
    order = nm._order(L)
    for p, j in enumerate(order):
        for t, i in enumerate(order[:p]):
            bound = gap_bound(n, t, L.nodes-1-p)
            if bound < 2:
                continue
            a = bound.bit_length()
            diff = nm._sub(c, aligned[j][:a], aligned[i][:a])[0]
            live, = c.allocate(1)
            c.ccx(enabled[i], enabled[j], live)
            gap = c.allocate(a)
            for src, dst in zip(diff, gap):
                c.ccx(live, src, dst)
            term = read_log(c, gap, bound, f, w, (i < k) == (j < k), relative)
            for r in (i, j):
                words[r] = nm._add(c, words[r], term)[0]
    restored = [c.allocate(u) for _ in words]
    for group in (range(k), range(k, L.nodes)):
        if not group:
            continue
        bank = [words[i][f-b:] for i in group]
        bank += [c.allocate(u) for _ in range((1 << (len(group)-1).bit_length())-len(group))]
        for flag in (0, 1):
            if flag:
                _rotate(c, bank, shift, backwards=True)
            for i, word in zip(group, bank):
                for src, dst in zip(word, restored[i]):
                    c.ccx(tags[i][flag], src, dst)
    return tuple(restored)
