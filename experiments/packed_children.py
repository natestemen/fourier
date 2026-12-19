"""Project the inverse Young induction when the right path is a saved seed.

This counter complements the general direct children in packed_table_cost.
See docs/qft/compiler/packed-children.md for the isometry and clock proof.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from .axial_lookup import generator, reprice
from .direct_clifford_cost import _pow2, _sort_cost, direct_core, kickback_cost
from .normalized_angles import best_rotation
from .slab_crossover import compare


def seed(shape, kind="row"):
    """One-based box order of a row, column or bandwise-column seed."""
    if any(x < 1 for x in shape) or any(a < b for a, b in zip(shape, shape[1:])):
        raise ValueError("expected a partition")
    boxes = [(i, j) for i, r in enumerate(shape, 1) for j in range(1, r+1)]
    if kind == "column":
        boxes.sort(key=lambda z: (z[1], z[0]))
    elif kind == "bands":
        boxes.sort(key=lambda z: (z[0].bit_length(), z[1], z[0]))
    elif kind != "row":
        raise ValueError("unknown seed order")
    return tuple(boxes)


def _odd(num, den):
    """Smallest odd integer >= (11/7)*sqrt(num/den), at least three."""
    u = 1+isqrt((121*num-1)//(49*den))
    return max(3, u | 1)


def waves(h, i, j, kind="row"):
    """Public upper bound at box (i,j) of a prefix of length at most h."""
    if min(i, j) < 1 or i*j > h:
        raise ValueError("impossible prefix box")
    if kind == "column":
        i, j = j, i
    elif kind == "bands":
        if i == 1:
            return 3
        r = 1 << (i.bit_length()-1)
        k = i-r+1
        u = h-i*j+(r-1)*k
        # Previous bands, vertical segment, then the horizontal hook product.
        num, den = h*u, k*(u+(r-1)**2)
        v = h-i*j+j-1
        if j > 1 and v*(r-k+j) < (v+(j-1)**2)*(r-k+1):
            return _odd(num*v, den*(v+(j-1)**2))
        return _odd(num*(r-k+1), den*(r-k+j))
    elif kind != "row":
        raise ValueError("unknown seed order")
    if i == 1:
        return 3
    u = h-i*j+i-1
    return _odd(h*u, j*(u+(i-1)**2))


def hook_ratio(prefix, bits=None):
    """Dimension ratio at the last insertion, exact or floored per update.

    The optional integer result has bits fractional places. Prefix validity
    (including the order of earlier labels) is promised by the caller.
    """
    i, j = prefix[-1]
    h = len(prefix)
    rows, columns = [0]*(h+1), [0]*(h+1)
    for a, b in prefix[:-1]:
        rows[a] += 1
        columns[b] += 1
    y = Fraction(h) if bits is None else h << bits
    for a in range(1, i):
        hook = rows[a]-j+i-a
        y = y*hook/(hook+1) if bits is None else y*hook//(hook+1)
    for b in range(1, j):
        hook = columns[b]-i+j-b
        y = y*hook/(hook+1) if bits is None else y*hook//(hook+1)
    return y


@lru_cache(maxsize=128)
def _pi_bounds(bits):
    """Dyadic outward enclosure by Machin's formula."""
    scale = 1 << (bits+12)

    def atan(d):
        value = Fraction()
        power = d
        for k in range(bits+16):
            term = Fraction((-1)**k, (2*k+1)*power)
            if abs(term)*scale < 1:
                end = value+term
                return min(value, end), max(value, end)
            value += term
            power *= d*d
        raise ArithmeticError("failed to enclose atan")

    x, y = atan(5)
    a, b = atan(239)
    return Fraction(int(scale*(16*x-4*b)), scale), Fraction(1+int(scale*(16*y-4*a)), scale)


@lru_cache(maxsize=8192)
def sine_square(c, bits):
    """Public integer approximating 2^bits sin²(pi/(2c)) to within one."""
    if c < 3 or c % 2 != 1 or bits < 2:
        raise ValueError("expected odd c >= 3 and at least two bits")

    def cos_bounds(x):
        value = term = Fraction(1)
        for k in range(1, bits+16):
            term *= -x*x/((2*k)*(2*k-1))
            if abs(term)*(1 << (bits+8)) < 1:
                end = value+term
                return min(value, end), max(value, end)
            value += term
        raise ArithmeticError("failed to enclose cosine")

    lo, hi = _pi_bounds(bits)
    lower = (1-cos_bounds(lo/c)[1])*(1 << (bits-1))
    upper = (1-cos_bounds(hi/c)[0])*(1 << (bits-1))
    word = round((lower+upper)/2)
    if max(upper-word, word-lower) > 1 or not 0 <= word < 1 << bits:
        raise ArithmeticError("invalid sine-square approximation")
    return word


def attenuation(prefix, kind, bits):
    """Scaled flag-zero probability including the final downward rounding."""
    c = waves(len(prefix), *prefix[-1], kind)
    return (hook_ratio(prefix, bits)*sine_square(c, bits)) >> bits


@dataclass(frozen=True)
class Tick:
    stage: int
    inverse: bool
    final: bool


def commands(shape, kind="row"):
    """Reference wave sequence for F-adjoint given a saved right path."""
    boxes = seed(shape, kind)
    for m in range(len(boxes), 1, -1):
        c = waves(m, *boxes[m-1], kind)
        for t in range(c):
            yield Tick(m, bool(t % 2), t+1 == c)


@lru_cache(maxsize=1024)
def _histogram(h, bands):
    """Counts for public candidates. H runs are transposition invariant."""
    scores = [0]*(_odd(h, 1)+1)
    kind = "bands" if bands else "row"
    scores[3] = h
    for i in range(2, h+1):
        for j in range(1, h//i+1):
            scores[waves(h, i, j, kind)] += 1
    return tuple((c, v) for c, v in reversed(list(enumerate(scores))) if v)


def _largest(h, count, bands):
    total = 0
    for c, frequency in _histogram(h, bands):
        used = min(count, frequency)
        total += c*used
        count -= used
        if count == 0:
            return total
    raise ArithmeticError("insufficient candidate boxes")


@lru_cache(maxsize=16384)
def schedule_blocks(v, bands=False):
    """Return (exclusive lower end, inclusive upper end, reserved ticks).

    Use exact caps for small children. Round larger caps up on a public
    mesh for calendar reuse. Every sweep still stops at its actual cap.
    """
    if type(v) is not int or v < 1:
        raise ValueError("positive child capacity required")
    out, hi = [], v
    while hi > 1:
        lo = max(1, 5*hi//8)
        scale = 1 << max(0, hi.bit_length()-5)
        top = ((hi+scale-1)//scale)*scale
        count = min(_largest(top, hi-lo, bands), (hi-lo)*_odd(hi, 1))
        out.append((lo, hi, count))
        hi = lo
    return tuple(out)


@dataclass(frozen=True)
class ChildCost:
    ordinary: int
    known: int
    calls: int
    generator_rotation_gates: int
    angle_bits: int

    @property
    def total(self):
        return self.ordinary + self.known


@lru_cache(maxsize=32768)
def _prices(v, s, p, b, mass, relative, bands, tables=False):
    ordinary = direct_core(v, p, b, s=s, mass=mass, relative=relative,
                           normalize=True, one_line=False)
    ordinary = reprice(ordinary, s, relative, tables)
    fallback = ordinary.total, ordinary.generator_calls, ordinary.generator_rotation_gates
    if v == 1:
        return fallback, fallback
    gen = generator(v, s, p, relative, tables)
    kick = kickback_cost(p).total
    atten = best_rotation(mass, p, relative=relative).total
    # A fixed ratio for each stage. Two hook lists with forward and inverse.
    pairs = v*(v-1)//2
    ratios = 4*pairs*(1000*s + 100*(s+2)*(b+2*s+1))
    # Public (row, column) -> (wave count, sine-square constant).
    entries = v*(v+1)//2*v.bit_length()
    constants = 2*entries*(120*s+b+1)
    directory = v*(atten + 100*(b+s+2)**2 + 10000*s)
    cache = 4*_sort_cost(_pow2(2*v), s) + 20000*s*v
    cost = ratios + constants + directory + cache
    calls = 0
    for lo, hi, ticks in schedule_blocks(v, bands):
        calls += ticks*(hi-1)
        controls = (hi-lo)*(2000*s + 50*(p+1) + 4*s*(p+1))
        tag = 2*(s+1)*(kick+500*s+4*(p+1)) + 1000*s*s
        cost += ticks*(controls+tag)
    cost += calls*(gen.total+1000*s)
    projection = cost, calls, calls*gen.rotations
    return fallback, min(projection, fallback)


def child_cost(n, m, cfg, *, relative=False, tables=False):
    """All direct Fourier children at one packed grid, excluding the gradient.

    Keep all existing precision, action and routing budgets. A 'known' call
    can still select the unrestricted implementation at small capacities.
    """
    grid = compare(n, m)
    s = n.bit_length()+2
    args = s, cfg.child_bits, cfg.weight_bits, cfg.child_mass_bits, relative
    w = grid.width
    base, row = _prices(w, *args, False, tables)
    _, band = _prices(w, *args, True, tables)
    known = [(2*m, row), (2*m, band)] + [
        (4*m, _prices(v, *args, False, tables)[1]) for v in grid.band_caps]
    totals = [sum(mult*price[i] for mult, price in known) for i in range(3)]
    return ChildCost(4*m*base[0], totals[0], 4*m*base[1]+totals[1],
                     4*m*base[2]+totals[2], cfg.child_bits)
