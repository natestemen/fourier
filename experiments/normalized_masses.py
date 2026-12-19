"""Bounded-width squared residues and two prefix moments for adjacent boxes.

This finite-size alternative is quadratic in the number of modes. All
operations, including the fixed-width quotient and inactive padding, are
reversible X/CX/CCX templates. Keep the work live through the read-only
uses, then reverse. See docs/qft/compiler/normalized-masses.md.
"""
from dataclasses import dataclass
from functools import lru_cache

from .shared_lookup_cost import GateCount


@dataclass(frozen=True)
class Layout:
    k: int
    d: int
    b: int
    star: bool = True

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.k, self.d, self.b)):
            raise ValueError("positive capacity, coordinate and precision widths required")

    @property
    def p(self):
        return self.b + (self.k-1).bit_length() + 5

    @property
    def e(self):
        return (4*self.d+4).bit_length()

    @property
    def mass(self):
        return self.b + 4*self.d + 1

    @property
    def prefix(self):
        return self.mass + self.k.bit_length()

    @property
    def nodes(self):
        return 2*self.k - int(self.star)


def _product(factors, p):
    mantissa, exponent = 1 << (p-1), 0
    for gap in factors:
        value = mantissa * gap
        shift = value.bit_length() - p
        mantissa, exponent = value >> shift, exponent+shift
    return mantissa, exponent


def residues(layout, x, y, active):
    """Classical reference, returning integers in units of 2^(-b-2d)."""
    L = layout
    if len(x) != L.k or len(y) != L.nodes-L.k or not 0 <= active <= L.k:
        raise ValueError("wrong number of coordinates")
    nodes = tuple(x) + tuple(y)
    order = _order(L)
    live = [i for i in order if _index(L, i) < active]
    if (any(not 0 <= nodes[i] < 1 << L.d for i in live)
            or any(nodes[i] >= nodes[j] for i, j in zip(live, live[1:]))):
        raise ValueError("live coordinates must interlace in range")
    out = [0]*L.nodes
    for i in live:
        lists = [[], []]
        for j in range(L.nodes):
            if i != j and _index(L, j) < active:
                lists[int((i < L.k) == (j < L.k))].append(abs(nodes[i]-nodes[j]))
        (a, u), (b, v) = (_product(gaps, L.p) for gaps in lists)
        out[i] = (((a << (L.b+2*L.d+1+u-v)) // b)+1) >> 1
    return tuple(out)


def _order(L):
    return sorted(range(L.nodes), key=lambda i:
                  2*i+int(not L.star) if i < L.k else 2*(i-L.k)+int(L.star))


def _index(L, i):
    return i if i < L.k else i-L.k+int(L.star)


def _one(c):
    bit, = c.allocate(1)
    c.x(bit)
    return bit


def _add(c, a, b, carry=None):
    """Non-destructive ripple into fresh wires. Return sum and high carry."""
    if carry is None:
        carry, = c.allocate(1)
    result = c.allocate(len(a))
    for x, y, z in zip(a, b, result, strict=True):
        nxt, = c.allocate(1)
        for src in (x, y, carry):
            c.cx(src, z)
        c.cx(carry, x)
        c.cx(carry, y)
        c.ccx(x, y, nxt)
        c.cx(carry, y)
        c.cx(carry, x)
        c.cx(carry, nxt)
        carry = nxt
    return result, carry


def _sub(c, a, b):
    inv = c.allocate(len(a))
    for src, dst in zip(b, inv, strict=True):
        c.cx(src, dst)
        c.x(dst)
    return _add(c, a, inv, _one(c))


def _mux(c, flag, a, b):
    out = c.allocate(len(a))
    for x, y, z in zip(a, b, out, strict=True):
        c.cx(y, z)
        c.cx(x, y)
        c.ccx(flag, y, z)
        c.cx(x, y)
    return out


def _multiply(c, a, b):
    """Schoolbook product. Each old partial row is disposable scratch."""
    p = len(a)
    column = c.allocate(1)
    low = ()
    for j, bit in enumerate(b):
        row = c.allocate(p)
        for src, dst in zip(a, row):
            c.ccx(src, bit, dst)
        if j:
            carry, = c.allocate(1)
            for x, y in zip(column, row, strict=True):
                nxt, = c.allocate(1)
                c.cx(carry, x)
                c.cx(carry, y)
                c.ccx(x, y, nxt)
                c.cx(carry, nxt)
                c.cx(x, y)
                c.cx(carry, y)
                carry = nxt
            row += (carry,)
        else:
            row += column
        low += row[:1]
        column = row[1:]
    return low + column


def _shift(c, a, amount, width):
    # Descend by powers of two, keeping only bits reachable by later shifts.
    for j in reversed(range(len(amount))):
        step = 1 << j
        size = width+step-1
        a += c.allocate(max(0, size+step-len(a)))
        a = _mux(c, amount[j], a[step:step+size], a[:size])
    return a[:width]


def _advance(c, L, m, e, gap):
    z = _multiply(c, m, gap)
    above = c.allocate(L.d+1)
    for j in reversed(range(L.d)):
        a, b, t = z[L.p+j], above[j+1], above[j]
        c.cx(a, t)
        c.cx(b, t)
        c.ccx(a, b, t)
    shift = c.allocate(L.d.bit_length())
    for j, bit in enumerate(shift):
        for i in range(1 << j, L.d+1, 1 << j):
            c.cx(above[i-1], bit)
    return (_shift(c, z, shift, L.p),
            _add(c, e, shift+c.allocate(L.e-len(shift)))[0])


def _constant(c, n, width):
    out = c.allocate(width)
    for j, bit in enumerate(out):
        if (n >> j) & 1:
            c.x(bit)
    return out


def _quotient(c, L, num, den, enabled):
    (a, u), (b, v) = num, den
    h = 2*L.d+2
    amount = _add(c, _sub(c, v, u)[0], _constant(c, h, L.e))[0]
    # The initial normalized quotient is in (1/2,2), hence one integer bit.
    b += c.allocate(1)
    quotient = ()
    for _ in range(L.b+2*L.d+2+h):
        a += c.allocate(1) if len(a) == L.p else ()
        diff, enough = _sub(c, a, b)
        a = c.allocate(1) + _mux(c, enough, diff, a)[:L.p]
        quotient = (enough,) + quotient
    kept = _shift(c, quotient, amount, L.mass+1)
    rounded = _add(c, kept[1:], c.allocate(L.mass), kept[0])[0]
    out = c.allocate(L.mass)
    for src, dst in zip(rounded, out):
        c.ccx(enabled, src, dst)
    return out


def build(c, L, x, y, active):
    """Append a forward table to a Circuit on disjoint unsigned input words.

    Return (squared residues, two prefix lists of (sum, moment) after each
    coordinate). Reverse this entire trace after the last controlled use.
    """
    nodes = tuple(x) + tuple(y)
    if (len(x) != L.k or len(nodes) != L.nodes or len(active) != L.k.bit_length()
            or any(len(z) != L.d for z in nodes)):
        raise ValueError("incompatible coordinate or active widths")
    enabled = [_sub(c, active, _constant(c, i+1, len(active)))[1] for i in range(L.k)]
    on = [enabled[_index(L, i)] for i in range(L.nodes)]
    order, gaps = _order(L), {}
    for pos, i in enumerate(order):
        for j in order[:pos]:
            gap = _sub(c, nodes[i], nodes[j])[0]
            ok, = c.allocate(1)
            c.ccx(on[i], on[j], ok)
            masked = c.allocate(L.d)
            c.x(gap[0])
            for src, dst in zip(gap, masked):
                c.ccx(ok, src, dst)
            c.x(masked[0])
            gaps[i, j] = gaps[j, i] = masked
    mass = []
    for i in range(L.nodes):
        pair = [(_constant(c, 1 << (L.p-1), L.p), c.allocate(L.e)) for _ in range(2)]
        for j in range(L.nodes):
            if i != j:
                same = int((i < L.k) == (j < L.k))
                pair[same] = _advance(c, L, *pair[same], gaps[i, j])
        mass.append(_quotient(c, L, *pair, on[i]))

    def prefixes(start, stop):
        total, moment = c.allocate(L.prefix), c.allocate(L.prefix+L.d)
        out = []
        for i in range(start, stop):
            term = _multiply(c, mass[i], nodes[i])
            total = _add(c, total, mass[i]+c.allocate(L.prefix-L.mass))[0]
            moment = _add(c, moment, term+c.allocate(L.prefix-L.mass))[0]
            out.append((total, moment))
        return tuple(out)

    return tuple(mass), prefixes(0, L.k), prefixes(L.k, L.nodes)


def _add_cost(n):
    return GateCount(0, 8*n, n)


def _sub_cost(n):
    return GateCount(n+1, n, 0) + _add_cost(n)


def _mul_cost(p, d):
    return GateCount(0, 5*p*(d-1), p*(2*d-1))


def _shift_cost(width, bits):
    return (bits*(width-1)+(1 << bits)-1)*GateCount(0, 3, 1)


@lru_cache(maxsize=512)
def table_cost(L):
    """Exact X, CX and CCX counts for build plus its adjoint."""
    k, d, p, e, n = L.k, L.d, L.p, L.e, L.nodes
    f, z, h = k.bit_length(), d.bit_length(), 2*d+2
    # on[i] and on[j] can be the same wire. Circuit.ccx reduces to cx.
    same = n-k
    ones = sum((k+1)//(2 << j)*(1 << j) + max(0, (k+1)%(2 << j)-(1 << j))
               for j in range(f))
    mask = (k*_sub_cost(f) + GateCount(ones)
            + (n*(n-1)//2)*(_sub_cost(d)+GateCount(2, 0, 1+d))
            + GateCount(0, same, -same))
    step = (_mul_cost(p, d) + GateCount(0, 2*d+sum(d >> j for j in range(z)), d)
            + _shift_cost(p, z) + _add_cost(e))
    quotient = (_sub_cost(e)+_add_cost(e)+GateCount(h.bit_count())
                + (L.b+2*d+2+h)*(_sub_cost(p+1)+(p+1)*GateCount(0, 3, 1))
                + _shift_cost(L.mass+1, e) + _add_cost(L.mass) + GateCount(0, 0, L.mass))
    prefix = _mul_cost(L.mass, d) + _add_cost(L.prefix) + _add_cost(L.prefix+d)
    return 2*(mask + n*((n-1)*step + GateCount(2) + quotient + prefix))


def _mul_space(p, d):
    return 1 + p*d + (p+1)*(d-1)


def _shift_space(src, width, bits):
    return max(0, width+(1 << bits)-1-src) + bits*(width-1)+(1 << bits)-1


def table_space(L):
    """Fresh output and scratch wires in build, excluding inputs and users."""
    n, p, d, e, u, w = L.nodes, L.p, L.d, L.e, L.mass, L.prefix
    q = L.b + 4*d + 4
    mask = L.k*(4*L.k.bit_length()+1) + n*(n-1)//2*(4*d+2)
    step = (_mul_space(p, d) + d+1+e + _shift_space(p+d, p, d.bit_length())
            + 2*e+1)
    quotient = (6*e+4 + q*(4*(p+1)+2) + _shift_space(q, u+1, e) + 4*u)
    prefix = _mul_space(u, d) + 2*(w-u) + 4*w+2*d+2
    return mask + n*(2*(p+e)+(n-1)*step+quotient+prefix) + 2*(2*w+d)
