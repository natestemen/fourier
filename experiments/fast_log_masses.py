"""Area-bounded residue tables via a core convolution and sparse tails.

The circuit price is a constructive upper bound. The Python evaluator
follows the fixed-point rules including integer negacyclic transforms.
See docs/qft/compiler/fast-log-masses.md for the geometric promise.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

from .normalized_masses import (
    Layout, _add_cost, _sub_cost, _mul_cost, _shift_cost, _mul_space, _shift_space,
)
from .reversible_join_probe import bitonic_comparators
from .shared_lookup_cost import GateCount, _merge_size, _sort_size, _swap, _greater


def _log(n):
    return (n-1).bit_length()


def _decompose(length):
    # Ring is Z[Y]/(Y^l+1), Y=X^m. 2m divides 2l.
    while length > 4:
        m = 1 << (_log(length)//2)
        length //= m
        yield m, length


def _tail_caps(n, k, radius, star):
    c = isqrt(4*(radius**2+n))-2*radius
    if star:
        return min(k, c+2), min(k-1, c)
    return min(k, c), min(k, c+1)


@dataclass(frozen=True)
class Plan:
    area: int
    layout: Layout
    radius: int
    tail_x: int
    tail_y: int
    frac: int
    mantissa: int
    scale: int
    fft_bits: int
    charge_bits: int
    convolution: GateCount
    routing: GateCount
    exponentials: GateCount
    pairs: GateCount
    finish: GateCount
    space: int

    @property
    def table(self):
        return self.convolution+self.routing+self.exponentials+self.pairs+self.finish


CHUNK = 8


def _convolution_price(length, c, w):
    """All forward, inverse and fold gates for one unnormalized convolution.

    Each butterfly has one addition and one subtraction, even with a
    negative twiddle. The kernel transform is a classical public constant.
    """
    price = GateCount()
    space = 0
    count = length
    leaf = length
    for m, leaf in _decompose(length):
        butterfly = count*_log(2*m)
        price += butterfly*(_add_cost(c)+_sub_cost(c)+_add_cost(w)+_sub_cost(w))
        price += count*_sub_cost(w)  # fold x^m into Y
        space += butterfly*(5*(c+w)+4) + count*(3*w+1)
        space += 2*count*c  # padded charge words and distinct first inputs
        count *= 2
    # Each signed c-bit leaf entry is split into four-bit windows.
    # Reuse a decoder across the leaf's outputs and complement the
    # truth table for a coefficient bit when a majority of entries are 1.
    groups = [min(4, c-j) for j in range(0, c, 4)]
    terms = leaf*len(groups)
    for q in groups:
        slots = 1 << q
        price += count*(GateCount(1, slots-1, slots-1)
                        + leaf*w*GateCount(1, slots//2))
        space += count*slots
    price += count*(terms-1)*_add_cost(w)
    space += count*(terms*w+(terms-1)*(2*w+1))
    return price, space


def _routing_price(L, radius, h, c):
    d, k, n = L.d, L.k, L.nodes
    a, size = 1 << _log(n), 2*radius
    # Mask and copy original keys. Compute active, inside, outside.
    price = n*(4*_sub_cost(d+1)+GateCount(4*d+8, 3*d+8, 2*d+8))
    # Merge the already sorted grids, routing signs back to dense order
    # and potential words forward, then back, on the same switches.
    switches = _merge_size(a, size)
    price += switches*(_greater(d+2)+_swap(d+3)+_swap(2)+2*_swap(h))
    # Public keys, neighbor flags, signed charge, matched payload XOR.
    price += (a+size)*(_sub_cost(d+1)+GateCount(d+6, h+c+6, h+d+8))
    price += n*_sub_cost(h)  # y uses the opposite sign
    space = (a+size)*(32*d+10*h+2*c+100) + switches*(d+2)
    # Pack tail coordinates independently for the two species by sorting
    # one flag. Route masses back by the stored swaps, select per live site.
    rows = 1 << _log(k)
    slots = 2*_sort_size(rows)
    price += slots*(GateCount(2, 0, 1)+_swap(d+1)+_swap(L.mass))
    price += n*L.mass*GateCount(0, 3, 1)
    space += slots + 2*rows*(d+1+2*L.mass)
    return price, space


def _exp_price(f, p):
    # One unary decoder per public CHUNK-bit subtable. A set coefficient
    # bit needs only a CNOT. Truncated products stay below 2.
    q = (f+CHUNK-1)//CHUNK
    z = 1 << CHUNK
    price = q*GateCount(1+p, z-1+z*p//2, z-1) + (q-1)*_mul_cost(p, p)
    space = q*(z+p+CHUNK)+(q-1)*_mul_space(p, p)
    return price, space


@lru_cache(maxsize=4096)
def at_radius(n, k, d, b, radius, *, star=True):
    """One admissible core [-radius,radius), at common translation n."""
    L = Layout(k, d, b, star)
    if (type(n) is not int or n <= 0 or (2*n).bit_length() > d or k > n+1
            or type(radius) is not int or not 1 <= radius <= n or radius & (radius-1)):
        raise ValueError("need d-bit translated coordinates and a power-of-two radius in [1,n]")
    N, h, e = L.nodes, 2*d+2, L.e
    tx, ty = _tail_caps(n, k, radius, star)
    tail = tx+ty
    f = b+_log(N)+8
    q = (f+CHUNK-1)//CHUNK
    p = b+_log(max(k, 3*q))+5
    size = 4*radius
    scale = sum(_log(2*m) for m, _ in _decompose(size))
    w = f+e+scale
    c = 2+sum(_log(m) for m, _ in _decompose(size))
    fft, fs = _convolution_price(size, c, w)
    routing, rs = _routing_price(L, radius, f+e, c)
    exp, es = _exp_price(f, p)
    z = d.bit_length()
    # Both operand orders, compare, select |gap|, test equal, mask to one.
    gap = 2*_sub_cost(d)+GateCount(2, 6*d+4, 3*d+5)
    step = (_mul_cost(p, d)+GateCount(0, 2*d+sum(d >> j for j in range(z)), d)
            + _shift_cost(p, z)+_add_cost(e))
    pair = gap+step
    pairs = 2*N*tail
    ps = (10*d+16 + _mul_space(p, d)+d+1+e+_shift_space(p+d, p, z)+2*e+1)
    # Reuse normalized_masses' final restoring division and prefix scans.
    quotient = (_sub_cost(e)+_add_cost(e)+GateCount(h.bit_count())
                + (L.b+2*d+2+h)*(_sub_cost(p+1)+(p+1)*GateCount(0, 3, 1))
                + _shift_cost(L.mass+1, e)+_add_cost(L.mass)+GateCount(0, 0, L.mass))
    prefix = _mul_cost(L.mass, d)+_add_cost(L.prefix)+_add_cost(L.prefix+d)
    finish = (N+tail)*(quotient+GateCount(2, e))+N*prefix
    qs = (2*(p+e)+6*e+4+(L.b+4*d+4)*(4*(p+1)+2)
          + _shift_space(L.b+4*d+4, L.mass+1, e)+4*L.mass)
    us = _mul_space(L.mass, d)+2*(L.prefix-L.mass)+4*L.prefix+2*d+2
    space = fs+rs+N*es+pairs*ps+(N+tail)*qs+N*us+2*(2*L.prefix+d)
    return Plan(n, L, radius, tx, ty, f, p, scale, w, c, 2*fft, 2*routing,
                2*N*exp, 2*pairs*pair, 2*finish, space)


@lru_cache(maxsize=512)
def fast_plan(n, k, d, b, *, star=True, relative=False):
    """Minimize charged gates among the power-of-two radii."""
    return min((at_radius(n, k, d, b, 1 << j, star=star) for j in range(n.bit_length())),
               key=lambda v: v.table.relative_total if relative else v.table.total)


def _rotate(a, shift):
    """Multiply by Y^shift modulo Y^len(a)+1."""
    q, r = divmod(shift, len(a))
    sign = -1 if q % 2 else 1
    return [-sign*t for t in a[len(a)-r:]]+[sign*t for t in a[:len(a)-r]]


def _fft(rows, mask, inverse=False):
    """Unnormalized transform. mask=-1 preserves exact charges."""
    m = len(rows)
    if m == 1:
        return rows
    out = [None]*m
    even = _fft(rows[::2], mask, inverse)
    odd = _fft(rows[1::2], mask, inverse)
    step = (2*len(rows[0])//m)*(-1 if inverse else 1)
    for j, (a, b) in enumerate(zip(even, odd)):
        spin = _rotate(b, j*step)
        out[j] = [(x+y) & mask for x, y in zip(a, spin)]
        out[j+m//2] = [(x-y) & mask for x, y in zip(a, spin)]
    return out


def _negacyclic(a, b, mask):
    """Scaled product modulo X^length+1 and 2^w, first factor signed."""
    n = len(a)
    out = [0]*n
    if n <= 4:
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                h = (i+j) % n
                out[h] = (out[h]+(x if i+j < n else -x)*y) & mask
        return out
    m, length = next(_decompose(n))
    padding = [[0]*length]*m
    fwd = _fft([a[i::m] for i in range(m)]+padding, -1)
    kernel = _fft([b[i::m] for i in range(m)]+padding, mask)
    values = _fft([_negacyclic(x, y, mask) for x, y in zip(fwd, kernel)], mask, True)
    for i in range(m):
        shifted = _rotate(values[m+i], 1)
        out[i::m] = [(x+y) & mask for x, y in zip(values[i], shifted)]
    return out


def _ln_ratio(a, b, terms, bits):
    # log(a/b) on [1,2] via the atanh series, floor each term.
    u, v = a-b, a+b
    x, y = u, v
    out = 0
    for j in range(terms):
        out += (x << (bits+1))//((2*j+1)*y)
        x, y = x*u*u, y*v*v
    return out


@lru_cache(maxsize=128)
def _ln2(terms, bits):
    return _ln_ratio(2, 1, terms, bits)


@lru_cache(maxsize=131072)
def _log_entry(gap, f):
    if not gap:
        return 0
    choice = _log(gap+1)-1
    terms = (f+10)//3
    work = f+_log(terms)+8
    minor = _ln_ratio(gap, 1 << choice, terms, work)
    return (choice << f)+((minor << f)//_ln2(terms, work))


def _logs(cfg, x, y):
    r, n = cfg.radius, cfg.area
    length = 2*r
    charges = [0]*(2*length)
    for source, sign in ((x, -1), (y, 1)):
        for site in source:
            if n-r <= site < n+r:
                charges[site-n+r] = sign
    kernel = [_log_entry(abs(i-length+1), cfg.frac) for i in range(2*length)]
    mask = (1 << cfg.fft_bits)-1
    raw = _negacyclic(charges, kernel, mask)
    return [t >> cfg.scale for t in raw[length-1:2*length-1]]


@lru_cache(maxsize=65536)
def _factor(j, digit, p):
    """Down-rounded factor 2^(digit / 2^(j*CHUNK)) on p-1 fractional bits."""
    w = p+_log(j*CHUNK)+1
    out = 1 << w
    for i in range(j*CHUNK):
        out = isqrt(out << (w+((digit >> i) & 1)))
    return out >> (w-p+1)


def _exp_fraction(z, f, p):
    q = (f+CHUNK-1)//CHUNK
    z <<= q*CHUNK-f
    out = 1 << (p-1)
    for j in range(1, q+1):
        digit = (z >> (CHUNK*(q-j))) & ((1 << CHUNK)-1)
        out = (out*_factor(j, digit, p)) >> (p-1)
    return out


def _compact(entries, n, radius, capacity):
    # Match the circuit's unstable sort: multiplication rounding depends
    # on the order of the tail slots. Inactive padding has key 1.
    size = 1 << _log(capacity)
    tags = [(int(n-radius <= t < n+radius), t) for t in entries]
    tags += [(1, 0)]*(size-len(tags))
    for i, j, ascending in bitonic_comparators(size):
        if (tags[i][0] > tags[j][0]) if ascending else (tags[i][0] < tags[j][0]):
            tags[i], tags[j] = tags[j], tags[i]
    return [t for skip, t in tags if not skip]


def _mass(cfg, site, log, opposite, same):
    L = cfg.layout
    p, f = cfg.mantissa, cfg.frac
    a = _exp_fraction(log, f, p)
    b = 1 << (p-1)
    exponent = log >> f
    for sources, sign in ((opposite, 1), (same, -1)):
        for src in sources:
            if src == site:
                continue
            updated = (a if sign == 1 else b)*abs(site-src)
            shift = updated.bit_length()-p
            if sign == 1:
                a = updated >> shift
            else:
                b = updated >> shift
            exponent += sign*shift
    # Normalized restoring division, using the modular exponent difference.
    h = 2*L.d+2
    shift = (h-exponent) % (1 << L.e)
    assert shift <= 2*h
    quotient = (a << (L.b+2*L.d+1+h))//b
    return ((quotient >> shift)+1) >> 1


def residues(cfg, x, y, active):
    """Reference. Supply the *translated* coordinates and arbitrary padded tails."""
    L, n, r = cfg.layout, cfg.area, cfg.radius
    if len(x) != L.k or len(y) != L.nodes-L.k or not 0 <= active <= L.k:
        raise ValueError("wrong capacity or active count")
    x = tuple(x[:active])
    y = tuple(y[:max(0, active-int(L.star))])
    first, second = (x, y) if L.star else (y, x)
    order = [t for pair in zip(first, second) for t in pair]
    if L.star:
        order.extend(x[-1:])
    if any(not 0 <= t <= 2*n for t in order) or any(
            a >= b for a, b in zip(order, order[1:])):
        raise ValueError("translated coordinates must strictly interlace")
    tx, ty = (_compact(nodes, n, r, L.k) for nodes in (x, y))
    if len(tx) > cfg.tail_x or len(ty) > cfg.tail_y:
        raise ValueError("the geometric tail promise is violated")
    logs = _logs(cfg, x, y)

    def one(t, sign, other, own, far, same_far):
        if n-r <= t < n+r:
            return _mass(cfg, t, sign*logs[t-n+r], far, same_far)
        return _mass(cfg, t, 0, other, own)

    alpha = tuple(one(t, 1, y, x, ty, tx) for t in x)
    beta = tuple(one(t, -1, x, y, tx, ty) for t in y)
    return alpha+(0,)*(L.k-len(x))+beta+(0,)*(L.nodes-L.k-len(y))


if __name__ == "__main__":
    from .normalized_masses import table_cost, table_space
    for n in (10000, 100000, 250000, 500000, 750000, 1000000, 1250000, 3000000):
        k, d = 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()
        result = fast_plan(n, k, d, 80)
        print(n, k, result.radius, result.tail_x+result.tail_y, result.table.total,
              "%.4f" % (result.table.total/table_cost(result.layout).total),
              result.space, table_space(result.layout))
