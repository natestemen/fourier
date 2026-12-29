"""A star walk with binary and ternary proposal intervals.

Let L=r+6 and z=floor(32 xl)+floor(32 yl)-64 h-sigma-13+32 L.
The interval width is (2+j) 2^a with a=max(0,floor(z/32)-1).
Set j=1 only if z>=32 and z mod 32 >=19. The lowest a bits of
the residual offset erase by Hadamards. The next pair is a uniform
binary or ternary digit. The same low H conditional on high=0
removes the low bit in both cases. One extra inverse public rotation
on the high bit, enabled for a trit, completes the erasure.

Let G=2^(h+sigma/64) be the original three-bit lower gap code.
For each mantissa v=8..15, ((v+1)/8)^2 / 2^(sigma/32) < 2^(11/32).
Since 1.5 <= 2^(19/32), before clipping, width/2^L is at most
(1+3u)*2^(-2/32) times the true squared entry. This is <31/32
for u<=2^-16. Clipping adds <=2K/2^L<=1/32 in the whole column.

Use D=(33/32+a+1+19j/32+2h+sigma/32-L-xl-yl)/2. Then D>=0
(the two log floors and remainder lose <(2+18)/32, bias 13/32).
The upper bound D<3d+4 follows as for the original correction.
The grouped acceptance amplitude is C_j (G/g) 2^-D where
C_j=s sqrt(K 2^((33+19j)/32)/(1+j/2)), s=sin(pi/(4t+2)).
Multiplying by sqrt(width/(K 2^L)) gives s 2^((xl+yl)/2)/g.
The larger C_1 is <1 by the integer test below. Both use the
original threshold guard bits. Rounding the factor 2^((33+19j)/32)
down at F=R+bit_length(K)+8 gives error <=1 ulp. Its maximum is
<4, so the existing 5K 2^-F squared-error allowance still holds.

One additional public-angle error <=2^-b per launch is reserved.
Use the old walk when the resulting error coefficient would grow.
See docs/qft/compiler/walk-tradeoff.md for the shared tape schedule.
"""
from functools import lru_cache
from math import isqrt

from attrs import frozen
from qualtran import QUInt
from qualtran.bloqs import arithmetic as ar, basic_gates as bg, mcmt

from .. import gap_logs, normalized_masses as nm
from .boolean import BooleanBloq, chunks
from .frontier import Ops
from .hybrid_kernels import _walk_class
from .particle import ParticleWalk, flags, predicates
from .resources import Schedule, retained
from .walk import ReadWord, copy, extend, gap_code, lookup, walk


@lru_cache(maxsize=512)
def rounds(k):
    """Use (11/7)^2 K 2^(52/32)/(3/2) <= (2t+1)^2, with pi < 22/7."""
    t = 1
    while (147*(2*t+1)**2)**32 < (242*k)**32 << 52:
        t += 1
    return t


def use_trits(k, d):
    cfg = walk.plan(k, d)
    return (2*rounds(k)+1)*(9+cfg.rank_bits) <= (2*cfg.rounds+1)*(8+cfg.rank_bits)


@lru_cache(maxsize=512)
def constant(k, R, trit):
    f = R+k.bit_length()+8
    scale = walk._scale(1, rounds(k), f)
    factor = walk.up._root(1 << (32*f+33+19*trit), 5)
    return min((1 << R)-1, isqrt(2*k*scale*factor//(2+trit)) >> (f-R))


def row(k, b, gap, xl, yl):
    """Reference exponent, trit flag and correction in units 2^(-b-1)."""
    h, sigma = walk.code(abs(gap))
    L = (k-1).bit_length()+6
    z = (xl >> (b-5))+(yl >> (b-5))-64*h-sigma-13+32*L
    a = max(0, z//32-1)
    j = int(z >= 32 and z % 32 >= 19)
    delta = ((33+32*(a+1+2*h-L)+19*j+sigma) << (b-5))-xl-yl
    return a, j, delta


def _gap(c, x, y, negative, star):
    # On a known rank order, simultaneous complements turn x-y into y-x.
    d = len(x)
    left, right = c.allocate(d), c.allocate(d)
    for src, dest in zip(x+y, left+right):
        c.cx(src, dest)
        c.cx(negative, dest)
    gap = nm._sub(c, left, right)[0]
    h, v = c.allocate(max(1, (d-1).bit_length())), c.allocate(3)
    searching = nm._one(c)
    for i in reversed(range(d)):
        found = Ops(c).and2(searching, gap[i])
        c.cx(found, searching)
        for j, bit in enumerate(h):
            if i >> j & 1:
                c.cx(found, bit)
        for j, bit in enumerate(v):
            if i+j >= 3:
                c.ccx(found, gap[i+j-3], bit)
    # Gap one for the star. Zero h and mantissa select sigma=0.
    key = Ops(c).mask(star, v+h)
    for src, dst in zip(v+h, key):
        c.cx(src, dst)
    return lookup(c, key[:3], 6, lambda i: walk.code(8+i)[1])+key[3:]


def _marks(c, live, key):
    marks = list(c.allocate(1))
    c.cx(live, marks[0])
    for bit in key:
        more = c.allocate(len(marks))
        for parent, child in zip(marks, more):
            c.ccx(parent, bit, child)
            c.cx(child, parent)
        marks.extend(more)
    return marks


@frozen
class TernaryCDF(BooleanBloq):
    """The permitted geometry is star interlacing with x_i < y_j iff i<=j."""
    k: int
    d: int
    b: int

    @property
    def widths(self):
        r = (self.k-1).bit_length()
        L, w = r+6, self.b+(4*self.d+4).bit_length()
        return dict(xs=self.k*self.d, logs=self.k*w, live=self.k, y=self.d, yl=w,
                    source=r, star=1, powers=(L.bit_length()+1)*self.k, ends=L*self.k)

    def write(self, c, xs, logs, live, y, yl, source, star, powers, ends):
        L, t = len(source)+6, Ops(c)
        l, u = L.bit_length(), 6+(L+8*self.d+12).bit_length()
        bias = nm._add(c, extend(c, yl[self.b-5:], u, True), t.constant(32*(L-1)-13, u))[0]
        total = c.allocate(L)
        negative = nm._one(c)
        labels = gap_logs._unary(c, source)
        for i, (x, log, flag, out, end) in enumerate(zip(
                chunks(xs, self.d), chunks(logs, len(yl)), live, chunks(powers, l+1),
                chunks(ends, L), strict=True)):
            code = _gap(c, x, y, negative, star[0])
            c.cx(labels[i], negative)
            value = nm._add(c, extend(c, log[self.b-5:], u, True), bias)[0]
            z = nm._sub(c, value, extend(c, code, u))[0]
            c.x(z[-1])
            trit = t.greater(z[:5], t.constant(18, 5))
            key = t.mask(t.and2(z[-1], flag), z[5:5+l]+(trit,))
            copy(c, key, out)
            width = c.allocate(L)
            for j, mark in enumerate(_marks(c, flag, key)):
                a = j % (1 << l)
                if a+1 < L:
                    c.cx(mark, width[a+1])
                if j >= 1 << l and a < L:
                    c.cx(mark, width[a])
            total = nm._add(c, total, width)[0]
            copy(c, total, end)


@frozen
class Select(BooleanBloq):
    k: int

    @property
    def widths(self):
        r = (self.k-1).bit_length()
        return dict(coin=r+6, ends=(r+6)*self.k, enable=1, rank=r, miss=1)

    def write(self, c, coin, ends, enable, rank, miss):
        t = Ops(c)
        prev = t.bit()
        for i, stop in enumerate(chunks(ends, len(coin))):
            before = t.greater(stop, coin)
            match = t.and2(before, enable[0])
            for j, bit in enumerate(rank):
                if i >> j & 1:
                    c.copy(match, bit)
                    c.copy(prev, bit)
            prev = match
        c.copy(prev, miss[0])
        c.copy(enable[0], miss[0])


@frozen
class TritCorrection(BooleanBloq):
    k: int
    d: int
    b: int

    @property
    def widths(self):
        _, groups, R = walk._widths(walk.plan(self.k, self.d), self.b)
        w = self.b+(4*self.d+4).bit_length()
        L = (self.k-1).bit_length()+6
        return dict(x=self.d, y=self.d, xl=w, yl=w, star=1, power=L.bit_length()+1,
                    coins=(groups+2)*R, enable=1, reject=1, negative=1)

    def write(self, c, x, y, xl, yl, star, power, coins, enable, reject, negative):
        cfg = walk.plan(self.k, self.d)
        t, b, L = Ops(c), self.b, cfg.rank_bits+6
        N, groups, R = walk._widths(cfg, b)
        coin, scale, *factors = chunks(coins, R)
        gap, h, sigma = gap_code(c, x, y, star[0])
        # Choose the trit bias classically and XOR the public difference.
        bias = 65-32*L
        delta = t.constant(bias << (b-5), N)
        flip = (bias ^ (bias+19)) << (b-5)
        for i, dst in enumerate(delta):
            if flip >> i & 1:
                c.cx(power[-1], dst)
        for term in (c.allocate(b)+power[:-1], c.allocate(b-5)+sigma+h):
            delta = nm._add(c, delta, extend(c, term, N))[0]
        for log in (xl, yl):
            delta = nm._sub(c, delta, extend(c, log, N, True))[0]

        bound = lookup(c, sigma, R+1, lambda j: walk.up._root(1 << (64*R+j), 6))
        bound = extend(c, bound, R+self.d)
        for j, flag in enumerate(h):
            shift = 1 << j
            bound = nm._mux(c, flag, c.allocate(shift)+bound[:-shift], bound)
        good = t.greater(bound, nm._multiply(c, coin, gap))
        limit = lookup(c, power[-1:], R, lambda j: constant(self.k, R, j))
        good = t.and2(good, t.greater(limit, scale))
        padded = extend(c, delta, groups*4)
        for i, (digit, test) in enumerate(zip(chunks(padded, 4), factors, strict=True)):
            threshold = lookup(c, digit, R+1, lambda j: walk._group_word(j, 4*i-b-1, R))
            good = t.and2(good, t.greater(threshold, test+c.allocate(1)))
        c.x(good)
        c.copy(t.and2(enable[0], good), reject[0])
        finite = t.bit()
        c.x(finite)
        c.cx(star[0], finite)
        c.copy(t.and2(enable[0], t.and2(finite, t.greater(y, x))), negative[0])

@frozen
class Offset(BooleanBloq):
    L: int

    @property
    def widths(self):
        L = self.L
        return dict(start=L, power=L.bit_length()+1, hit=1, offset=L, flags=L)

    def write(self, c, start, power, hit, offset, flags):
        copy(c, Ops(c).mask(hit[0], start), offset)
        for a, mark in enumerate(_marks(c, hit[0], power[:-1])[:self.L]):
            c.copy(mark, flags[a])


@frozen
class LeanWalk(Schedule):
    """One enabled star slot. Same finite tolerances as ParticleWalk."""
    k: int
    d: int
    b: int

    @property
    def widths(self):
        result = ParticleWalk(self.k, self.d, self.b).widths
        if use_trits(self.k, self.d):
            result["signal"] += 1
        return result

    def operations(self):
        k, d, b = self.k, self.d, self.b
        if not use_trits(k, d):
            yield ParticleWalk(k, d, b), 1
            return
        cfg = walk.plan(k, d)
        _, groups, R = walk._widths(cfg, b)
        r, L, Q = cfg.rank_bits, cfg.rank_bits+6, (groups+2)*R
        f, w = k.bit_length(), d+b+(4*d+4).bit_length()
        t = rounds(k)
        launches, phases = 2*t+1, 2*t
        yield from retained(ReadWord(k, w+1), t+1)
        yield from retained(TernaryCDF(k, d, b), t+1)
        yield from retained(ReadWord(k, w), t+1)
        yield Select(k), launches
        yield from retained(ReadWord(k, L+L.bit_length()+1), launches)
        yield from retained(Offset(L), launches)
        yield ar.Add(QUInt(L)).adjoint(), t+1
        yield ar.Add(QUInt(L)), t
        yield TritCorrection(k, d, b), launches
        yield bg.Hadamard(), (2*Q+2)*launches
        yield bg.XGate(), 2*launches
        yield bg.CHadamard(), (2*L+r+1)*launches
        # Extract the offset bits at a,a+1, consume a binary or ternary
        # digit, then scatter using the same flags. Suffix XORs give the
        # low H controls. A hit-controlled high-bit test and a trit test
        # supply the two additional enables.
        yield bg.TwoBitCSwap(), 4*(L-1)*launches
        yield from flags(2*launches)
        yield mcmt.MultiControlZ((0,)*(r+L+4+Q)), phases
        yield bg.ZGate(), t
        yield bg.CSwap(r), 1
        yield from predicates(f, 10*launches+1)
        yield from predicates(r, 2*r*launches)
        yield from flags((32+4*r)*launches)
        kicks = k.bit_count()
        yield ar.Add(QUInt(b+2)), kicks*launches
        yield bg.CNOT(), (2*(96+32*r)+16*L+16+kicks*(12*(b+2)+2*(b+1)+2*(b+3)))*launches


@lru_cache(maxsize=8192)
def walk_cost(k, d, b):
    """Integer Toffoli-class count of LeanWalk, omitting Clifford masks."""
    if not use_trits(k, d):
        return _walk_class(k, d, b)
    cfg = walk.plan(k, d)
    n, groups, coin = walk._widths(cfg, b)
    r, t = cfg.rank_bits, rounds(k)
    L = r+6
    f, l, j = k.bit_length(), L.bit_length(), max(1, (d-1).bit_length())
    w, u = d+b+(4*d+4).bit_length(), 6+(L+8*d+12).bit_length()

    def read(width):
        return (1 << r)-1+k*width

    mantissa = sum(max(d-i, 0) for i in (1, 2, 3))
    code = 2*d+mantissa+j+3+7
    cdf = u+(1 << r)-1+k*(code+2*u+5+1+l+1+(1 << (l+1))-1+L)
    tapes = read(w+1)+cdf+read(w)
    select = k*(L+1)+read(L+l+1)+L+(1 << l)-1+L-1+4*(L-1)+2
    gap = 5*d+mantissa+7
    correction = (gap+4*n+63+j*(coin+d)+(2*d-1)*coin+coin+d+1+coin+1
                  + groups*(coin+17)+d+3)
    controls = 10*f+2*r*r+32+4*r+k.bit_count()*(b+1)
    phase = r+L+3+(groups+2)*coin
    return (t+1)*tapes+(2*t+1)*(select+correction+controls)+2*t*phase+f+r
