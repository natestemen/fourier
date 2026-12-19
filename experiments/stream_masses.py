"""Stream a finite normalized residue table, optionally with a shape-area promise.

Use plan(Layout(K,d,b), area=n) to price the star cells. For signed
deletion use Layout(K,d,b,False) and left_only=True. Omitting area
works on general interlacing inputs. See docs/qft/compiler/stream-masses.md.
"""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

from . import normalized_masses as nm
from .shared_lookup_cost import GateCount


@dataclass(frozen=True)
class Plan:
    gates: GateCount
    peak: int
    retained: int
    product_bits: int
    mantissa: int


def _parameters(L, area, left_only, stream):
    if not isinstance(L, nm.Layout):
        raise ValueError("expected a normalized Layout")
    if area is not None and (type(area) is not int or area < 1 or 2*area >= 1 << L.d):
        raise ValueError("translated area must fit the coordinate width")
    if type(left_only) is not bool or type(stream) is not bool:
        raise ValueError("expected Boolean switches")
    p = 1 + (2*L.k*((1 << (L.b+1))+1)-1).bit_length()
    return SimpleNamespace(p=p, d=L.d, b=L.b, e=L.e, mass=L.mass)


def _limit(area, pos):
    j = 1+pos//2
    return max(0, (area-3*j*(j-1)//2)//j)


def _booth_cost(p, width, unit_edges):
    w, h = p+2, width//2+1
    pairs = (width+1)//2
    # One sign-extension bit from each of the first h-1 rows is copied twice.
    cx = (4*pairs + (h-1)*w + 2*(h-1)
          + w + (h-1)*(5*(w-1)+2))
    ccx = p*(width+1)+pairs+h*(w-1)
    # Two zero guards, three flags per full pair, w partial bits and w-1
    # fresh carries per row, then two sign copies before each later row.
    space = 2+3*pairs+h*(2*w-1)+2*(h-1)
    if unit_edges:
        # Known low/high ones remove two ANDs per partial word. The
        # negative low digit is never a multiple of four on an odd input.
        folds = 2*(width+1)
        cx += folds+2-w
        ccx -= folds+w-2
        space -= w-2
    return GateCount(2*pairs, cx, ccx), space


@lru_cache(maxsize=512)
def _multiplier(p, width, unit_edges=False):
    simple = nm._mul_cost(p, width)
    booth, space = _booth_cost(p, width, unit_edges)
    if booth.total < simple.total:
        return booth, space, True
    return simple, nm._mul_space(p, width), False


@lru_cache(maxsize=4096)
def _step(p, e, width):
    """One unidirectional gap, normalized update and its scratch."""
    z = width.bit_length()
    mul, temporary, _ = _multiplier(p, width, True)
    gates = (nm._sub_cost(width)+GateCount(3, 0, width+1)+mul
             + GateCount(0, 2*width+sum(width >> j for j in range(z)), width)
             + nm._shift_cost(p, z) + nm._add_cost(e))
    space = (4*width+3+temporary+width+1+e
             + nm._shift_space(p+width, p, z)+2*e+1)
    return gates, space


@lru_cache(maxsize=4096)
def _widths(k, d, star, area, left_only, p, e):
    # Count thresholds instead of enumerating all K^2 directed pairs.
    # If i<j the gap fits B(i)+B(N-1-j). Only bit lengths affect cost.
    n = 2*k-int(star)
    rows = k if left_only else n
    if area is None:
        unit, size = _step(p, e, d)
        return rows*(n-1)*unit, (n-1)*size, rows*(n-1)*d, rows*(n-1)*size
    neg = [-_limit(area, t) for t in range(n)]
    history = [0]*d
    peak = 0
    # Each bit t>=1 adds to the base charge for a one-bit gap.
    memory = [_step(p, e, w)[1] for w in range(1, d+1)]
    delta = [memory[t]-memory[t-1] for t in range(1, d)]
    for i in range(int(left_only and not star), n, 2 if left_only else 1):
        j = n-1-i
        size = (n-1)*memory[0]
        for t, extra in enumerate(delta, 1):
            # f=-B. Count f(s)<1-2^t-f(j) over all s<i and reflect.
            threshold = 1-(1 << t)
            count = (bisect_left(neg, threshold-neg[j], 0, i)
                     + bisect_left(neg, threshold-neg[i], 0, j))
            history[t] += count
            size += count*extra
        peak = max(peak, size)
    history[0] = rows*(n-1)
    product_bits = sum(history)
    history.append(0)
    gates = GateCount()
    for t in range(d):
        gates += (history[t]-history[t+1])*_step(p, e, t+1)[0]
    return gates, peak, product_bits, sum((history[t]-history[t+1])*memory[t] for t in range(d))


def _network_size(n):
    z = (n-1).bit_length()
    return (1 << z)*(z-1)+1


def _alignment(L, area, left_only):
    n, d, f = L.nodes, L.d, L.k.bit_length()
    lengths = (L.k, n-L.k)
    # Separate live flags even when two positions have the same rank.
    live = sum((i+1).bit_count() for i in range(L.k))
    ones = 2*live-int(L.star)
    gates = n*nm._sub_cost(f) + GateCount(ones)
    space = n*(4*f+1)
    if area is not None:
        gates += (nm._sub_cost(f)+GateCount(L.k.bit_count()+area.bit_count())
                  + n*(nm._sub_cost(d)+GateCount(0, 4, 1+2*d))
                  + sum(_network_size(size) for size in lengths if size)*(d+1)*GateCount(0, 2, 1))
        space += (4*f+1+d+n*(3*d+3)
                  + (d+1)*sum(1 << (size-1).bit_length() for size in lengths if size))
        amounts = lengths[:1] if left_only else lengths
        gates += L.mass*(2*sum(amounts)*GateCount(0, 0, 1)
                         +sum(_network_size(size) for size in amounts if size)*GateCount(0, 2, 1))
        # Mass unalignment uses the row outputs as the rotated tape.
        space += L.mass*sum(1 << (size-1).bit_length() for size in amounts if size)
    return gates, space


def _row_finish(L, p):
    d, e, u, h = L.d, L.e, L.mass, 2*L.d+2
    q = L.b+4*d+4
    gates = (GateCount(4)+nm._sub_cost(e)+nm._add_cost(e)+GateCount(h.bit_count())
             + q*(nm._sub_cost(p+1)+(p+1)*GateCount(0, 3, 1))
             + nm._shift_cost(u+1, e)+nm._add_cost(u)+GateCount(0, 0, u))
    space = (2*(p+e)+6*e+4+q*(4*(p+1)+2)
             + nm._shift_space(q, u+1, e)+4*u)
    return gates, space


def _scan(L, left_only):
    d, w, u = L.d, L.prefix, L.mass
    gates, space, write = nm._add_cost(w), 3*w-u+1, w
    if not left_only:
        mul, scratch, _ = _multiplier(u, d)
        gates += mul+nm._add_cost(w+d)
        space += scratch+3*w-u+2*d+1
        write += w+d
    return gates, space, write


@lru_cache(maxsize=16384)
def plan(L, *, area=None, left_only=False, stream=True):
    """Price column and row mass tables, including full cleanup.

    The peak and retained counts exclude original input wires. In streamed
    mode the row and scan tapes recycle the same scratch. In retained mode
    the entire history remains live through the walk.
    """
    cfg = _parameters(L, area, left_only, stream)
    p, rows = cfg.p, L.k if left_only else L.nodes
    alignment, base = _alignment(L, area, left_only)
    costs, scratch, bits, rest = _widths(L.k, L.d, L.star, area, left_only, p, L.e)
    finish, finish_space = _row_finish(L, p)
    scan, scan_space, output = _scan(L, left_only)
    groups = 1+int(not left_only and L.nodes > L.k)
    base += groups*output
    body = costs+rows*(finish+scan)
    if stream:
        fixed = base + rows*(L.mass+output)
        peak = fixed+max(scratch+finish_space, scan_space)
        forward = alignment+2*body+GateCount(0, rows*(L.mass+output), 0)
    else:
        fixed = peak = base+rest+rows*(finish_space+scan_space)
        forward = alignment+body
    return Plan(2*forward, peak, fixed, bits, p)


def _multiply(c, m, b, unit_edges=False):
    """Signed radix-4 Booth rows with two internal sign-extension bits."""
    p, width = len(m), len(b)
    if not _multiplier(p, width, unit_edges)[2]:
        return nm._multiply(c, m, b)

    def partial(flag, i, target):
        if unit_edges and i in (0, p-1):
            c.cx(flag, target)
        else:
            c.ccx(flag, m[i], target)

    first, zero = c.allocate(2)
    padded = (first,)+b+(zero,)
    low, acc = (), None
    for j in range(width//2+1):
        row = c.allocate(p+2)
        if 2*j < width:
            a, v, t = padded[2*j:2*j+3]
            one, aux, two = c.allocate(3)
            c.cx(a, one)
            c.cx(v, one)
            c.cx(v, aux)
            c.cx(t, aux)
            c.x(one)
            c.ccx(one, aux, two)
            c.x(one)
            for i in range(p):
                partial(one, i, row[i])
                partial(two, i, row[i+1])
            if 2*j+1 < width:
                for y in row:
                    c.cx(t, y)
            carry = t
        else:
            for i in range(p):
                partial(b[-1], i, row[i])
            carry = zero
        if unit_edges and acc is None:
            nxt, = c.allocate(1)
            c.ccx(carry, row[0], nxt)
            c.cx(carry, row[0])
            c.cx(nxt, row[1])
        else:
            for i, y in enumerate(row[:-1]):
                nxt, = c.allocate(1)
                if acc is None:
                    c.ccx(carry, y, nxt)
                else:
                    x = acc[i]
                    c.cx(carry, x)
                    c.cx(carry, y)
                    c.ccx(x, y, nxt)
                    c.cx(carry, nxt)
                    c.cx(x, y)
                c.cx(carry, y)
                carry = nxt
            if acc is not None:
                c.cx(acc[-1], row[-1])
            c.cx(carry, row[-1])
        low += row[:2]
        acc = row[2:]
        if j < width//2:
            copies = c.allocate(2)
            for target in copies:
                c.cx(row[-1], target)
            acc += copies
    return (low+acc)[:p+width]


def _advance(c, cfg, m, exp, gap):
    """Short-gap update, with the low bit of the retained mantissa set."""
    d, p = len(gap), cfg.p
    z = _multiply(c, m, gap, True)
    above = c.allocate(d+1)
    for j in reversed(range(d)):
        x, y, target = z[p+j], above[j+1], above[j]
        c.cx(x, target)
        c.cx(y, target)
        c.ccx(x, y, target)
    shift = c.allocate(d.bit_length())
    for j, bit in enumerate(shift):
        for i in range(1 << j, d+1, 1 << j):
            c.cx(above[i-1], bit)
    high = nm._shift(c, z, shift, p)[1:]
    return ((nm._one(c),)+high,
            nm._add(c, exp, shift+c.allocate(cfg.e-len(shift)))[0])


class _Tape:
    """One disposable subroutine, holding only wires allocated by that call."""
    def __init__(self, circuit):
        self.c = circuit
        self.work = []
        self.start = len(circuit.gates)

    def allocate(self, n):
        out = self.c.allocate(n)
        self.work.extend(out)
        return out

    def __getattr__(self, name):
        return getattr(self.c, name)

    def copy_and_clear(self, source, targets):
        stop = len(self.c.gates)
        for src, dst in zip(source, targets, strict=True):
            self.c.cx(src, dst)
        self.c.append(g.inverse() for g in reversed(self.c.gates[self.start:stop]))
        self.c.release(self.work)


def _rotate(c, records, shift, *, backwards=False):
    """Cyclic shift toward higher rank or its inverse, one cycle at a time."""
    size = len(records)
    for j in range((size-1).bit_length()):
        bit = shift[j]
        step = 1 << j
        for i in range(step):
            rest = range(i+step, size, step)
            for t in reversed(rest) if backwards else rest:
                for a, b in zip(records[i], records[t], strict=True):
                    c.cx(a, b)
                    c.ccx(bit, b, a)
                    c.cx(a, b)


def _align(c, L, nodes, active, area):
    f = L.k.bit_length()
    live = [nm._sub(c, active, nm._constant(c, nm._index(L, i)+1, f))[1]
            for i in range(L.nodes)]
    if area is None:
        return nodes, live, (), ()
    center = nm._constant(c, area, L.d)
    shift = nm._sub(c, nm._constant(c, L.k, f), active)[0]
    arranged, enabled, tags = [], [], []
    for group in (range(L.k), range(L.k, L.nodes)):
        if not group:
            continue
        bank = [c.allocate(L.d+1) for _ in range(1 << (len(group)-1).bit_length())]
        for i, word in zip(group, bank):
            ge = nm._sub(c, nodes[i], center)[1]
            hi, lo = c.allocate(2)
            c.ccx(live[i], ge, hi)
            c.cx(live[i], lo)
            c.cx(hi, lo)
            c.cx(hi, word[-1])
            for src, dst in zip(nodes[i], word):
                c.ccx(hi, src, dst)
            tags.append((lo, hi))
        _rotate(c, bank, shift)
        for i, word in zip(group, bank):
            lo, _ = tags[i]
            c.cx(lo, word[-1])
            for src, dst in zip(nodes[i], word):
                c.ccx(lo, src, dst)
            arranged.append(word[:-1])
            enabled.append(word[-1])
    return tuple(arranged), enabled, tags, shift


def _row(c, cfg, L, i, positions, nodes, enabled, limits):
    pair = [(nm._constant(c, (1 << (cfg.p-1))+1, cfg.p), c.allocate(cfg.e)) for _ in range(2)]
    for j in range(L.nodes):
        if i == j:
            continue
        hi, lo = (i, j) if positions[i] > positions[j] else (j, i)
        width = L.d
        if limits:
            upper = limits[positions[lo]] + limits[L.nodes-1-positions[hi]]
            width = max(1, upper.bit_length())
        raw = nm._sub(c, nodes[hi][:width], nodes[lo][:width])[0]
        both, = c.allocate(1)
        c.ccx(enabled[hi], enabled[lo], both)
        gap = c.allocate(width)
        c.x(raw[0])
        for src, dst in zip(raw, gap):
            c.ccx(both, src, dst)
        c.x(gap[0])
        same = int((i < L.k) == (j < L.k))
        pair[same] = _advance(c, cfg, *pair[same], gap)
    return nm._quotient(c, cfg, *pair, enabled[i])


def _next(c, L, source, mass, previous, left_only):
    padding = L.prefix-L.mass
    total = nm._add(c, previous[:L.prefix], mass+c.allocate(padding))[0]
    if left_only:
        return total
    term = _multiply(c, mass, source)
    moment = nm._add(c, previous[L.prefix:], term+c.allocate(padding))[0]
    return total+moment


def build(c, L, x, y, active, *, area=None, left_only=False, stream=True):
    """Emit the table and return mass words and inclusive prefix lists.

    The same interface as normalized_masses.build. In left-only mode the
    Y prefix list and the moment field are empty. Input words must be
    disjoint. If area is given, inputs must satisfy the translated
    shape-rank bounds in the note. Streamed scratch can be reused on
    clean return before applying the entire adjoint.
    """
    cfg = _parameters(L, area, left_only, stream)
    nodes = tuple(x)+tuple(y)
    if (len(x) != L.k or len(nodes) != L.nodes or len(active) != L.k.bit_length()
            or any(len(z) != L.d for z in nodes)):
        raise ValueError("mismatched input widths")
    ordered, on, tags, shift = _align(c, L, nodes, active, area)
    rows = L.k if left_only else L.nodes
    limits = [_limit(area, t) for t in range(L.nodes)] if area is not None else []
    positions = [0]*L.nodes
    for pos, i in enumerate(nm._order(L)):
        positions[i] = pos
    groups = [range(L.k)]
    if rows > L.k:
        groups.append(range(L.k, rows))
    span = L.prefix if left_only else 2*L.prefix+L.d
    initial = [c.allocate(span) for _ in groups]
    if tags:
        restored = [c.allocate(L.mass) for _ in range(rows)]
        pads = [[c.allocate(L.mass) for _ in range((1 << (len(group)-1).bit_length())-len(group))]
                for group in groups]
    if stream:
        aligned = [c.allocate(L.mass) for _ in range(rows)]
        prefix = [c.allocate(span) for _ in range(rows)]
        for i in range(rows):
            tape = _Tape(c)
            answer = _row(tape, cfg, L, i, positions, ordered, on, limits)
            tape.copy_and_clear(answer, aligned[i])
    else:
        aligned = [_row(c, cfg, L, i, positions, ordered, on, limits) for i in range(rows)]
        prefix = [None]*rows
    if tags:
        for group, padding in zip(groups, pads):
            for i in group:
                for src, dst in zip(aligned[i], restored[i]):
                    c.ccx(tags[i][0], src, dst)
            _rotate(c, [aligned[i] for i in group]+padding, shift, backwards=True)
            for i in group:
                for src, dst in zip(aligned[i], restored[i]):
                    c.ccx(tags[i][1], src, dst)
    else:
        restored = aligned
    for group, previous in zip(groups, initial):
        for i in group:
            if stream:
                tape = _Tape(c)
                answer = _next(tape, L, nodes[i], restored[i], previous, left_only)
                tape.copy_and_clear(answer, prefix[i])
            else:
                prefix[i] = _next(c, L, nodes[i], restored[i], previous, left_only)
            previous = prefix[i]
    pairs = tuple((z[:L.prefix],z[L.prefix:]) for z in prefix)
    return tuple(restored), pairs[:L.k], pairs[L.k:]


def residues(L, x, y, active, *, area=None):
    """Integer model of the odd update. Reject violations of the gap promise."""
    cfg = _parameters(L, area, False, True)
    if len(x) != L.k or len(y) != L.nodes-L.k or not 0 <= active <= L.k:
        raise ValueError("incompatible active count or list lengths")
    coords = tuple(x)+tuple(y)
    order = nm._order(L)
    live = [i for i in order if nm._index(L, i) < active]
    if (any(not 0 <= coords[i] < 1 << L.d for i in live)
            or any(coords[i] >= coords[j] for i, j in zip(live, live[1:]))):
        raise ValueError("live coordinates must interlace strictly")
    if area is not None:
        for i, slot in enumerate(order):
            if nm._index(L, slot) >= active:
                continue
            value = coords[slot]-area
            pos = i if value < 0 else L.nodes-1-i-2*(L.k-active)
            if abs(value) > _limit(area, pos):
                raise ValueError("area rank bound fails")

    def product(i, same):
        mantissa, exponent = (1 << (cfg.p-1))+1, 0
        for j in range(L.nodes):
            if (i == j or nm._index(L, j) >= active or
                    ((i < L.k) == (j < L.k)) != same):
                continue
            exact = mantissa*abs(coords[i]-coords[j])
            shift = exact.bit_length()-cfg.p
            mantissa = (exact >> shift) | 1
            exponent += shift
        return mantissa, exponent

    values = [0]*L.nodes
    for i in live:
        m, a = product(i, False)
        r, b = product(i, True)
        values[i] = (((m << (L.b+2*L.d+1+a-b)) // r)+1) >> 1
    return tuple(values)
