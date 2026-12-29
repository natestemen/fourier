"""Reversible proposal and correction oracles for the fused particle walk."""
from attrs import frozen

from .. import gap_logs, normalized_masses as nm, qft_walk_tradeoff as walk
from .boolean import BooleanBloq, chunks
from .decoder import select
from .frontier import Ops


def copy(c, src, dst):
    for x, y in zip(src, dst, strict=True):
        c.copy(x, y)


def extend(c, word, width, signed=False):
    if width <= len(word):
        return word[:width]
    return word+((word[-1],)*(width-len(word)) if signed else c.allocate(width-len(word)))


def lookup(c, key, width, f):
    out = c.allocate(width)
    for i, flag in enumerate(gap_logs._unary(c, key)):
        value = f(i)
        for j, bit in enumerate(out):
            if value >> j & 1:
                c.cx(flag, bit)
    return out


def gap_code(c, x, y, star):
    """Return |x-y|, h and sigma. The star always has unit gap."""
    t, d = Ops(c), len(x)
    diff, positive = nm._sub(c, x, y)
    negated = nm._sub(c, c.allocate(d), diff)[0]
    gap = nm._mux(c, star, t.constant(1, d), nm._mux(c, positive, diff, negated))
    leading = c.allocate(max(1, (d-1).bit_length()))
    mantissa = c.allocate(3)
    searching = nm._one(c)
    for i in reversed(range(d)):
        found = t.and2(searching, gap[i])
        c.cx(found, searching)
        for j, bit in enumerate(leading):
            if i >> j & 1:
                c.cx(found, bit)
        for j, bit in enumerate(mantissa):
            if i+j >= 3:
                c.ccx(found, gap[i+j-3], bit)
    return gap, leading, lookup(c, mantissa, 6, lambda i: walk.code(i+8)[1])


@frozen
class ReadWord(BooleanBloq):
    """Addressable read of quantum data. Out-of-range addresses read zero."""
    k: int
    w: int

    @property
    def widths(self):
        return dict(address=max(1, (self.k-1).bit_length()), data=self.k*self.w, value=self.w)

    def write(self, c, address, data, value):
        target = c.allocate(self.w)
        for bit, word in zip(gap_logs._unary(c, address), chunks(data, self.w)):
            select(c, bit, word, target)
        copy(c, target, value)


@frozen
class ColumnCDF(BooleanBloq):
    """Active-row dyadic powers and inclusive prefix sums for one column.

    The star record carries zero log. Each X and log array is low word first.
    """
    k: int
    d: int
    b: int

    @property
    def widths(self):
        w = self.b+(4*self.d+4).bit_length()
        L = walk.plan(self.k, self.d).proposal_bits
        return dict(xs=self.k*self.d, logs=self.k*w, live=self.k, y=self.d, yl=w,
                    star=1, powers=L.bit_length()*self.k, ends=(L+1)*self.k)

    def write(self, c, xs, logs, live, y, yl, star, powers, ends):
        t = Ops(c)
        L = walk.plan(self.k, self.d).proposal_bits
        l, u = L.bit_length(), 6+(L+8*self.d+12).bit_length()
        # Fold the two public offsets and the column log once per column.
        col = extend(c, yl[self.b-5:], u, True)
        bias = nm._add(c, col, t.constant(32*L-14, u))[0]
        total = c.allocate(L+1)
        for x, log, flag, p, dest in zip(chunks(xs, self.d), chunks(logs, len(yl)), live,
                                          chunks(powers, l), chunks(ends, L+1), strict=True):
            _, h, sigma = gap_code(c, x, y, star[0])
            value = nm._add(c, extend(c, log[self.b-5:], u, True), bias)[0]
            z = nm._sub(c, value, extend(c, sigma+h, u))[0]
            power = nm._mux(c, z[-1], c.allocate(l), z[5:5+l])
            marks = gap_logs._unary(c, power)
            width = t.mask(flag, tuple(marks[:L+1]))
            total = nm._add(c, total, extend(c, width, L+1))[0]
            copy(c, t.mask(flag, power), p)
            copy(c, total, dest)


@frozen
class RankSelect(BooleanBloq):
    """XOR the interval rank or set overflow. Leave the coin unchanged."""
    k: int

    @property
    def widths(self):
        cfg = walk.plan(self.k, 1)
        L = cfg.proposal_bits
        return dict(coin=L, ends=(L+1)*self.k, enable=1, rank=cfg.rank_bits, miss=1)

    def write(self, c, coin, ends, enable, rank, miss):
        t = Ops(c)
        extended = coin+c.allocate(1)
        prev = t.bit()
        for i, stop in enumerate(chunks(ends, len(extended))):
            before = t.greater(stop, extended)
            active = t.bit()
            c.cx(before, active)
            c.cx(prev, active)
            match = t.and2(active, enable[0])
            for j, bit in enumerate(rank):
                if i >> j & 1:
                    c.copy(match, bit)
            prev = before
        c.x(prev)
        c.copy(t.and2(prev, enable[0]), miss[0])


@frozen
class Correction(BooleanBloq):
    """XOR rejection for all comparison coins and return the finite-pair sign."""
    k: int
    d: int
    b: int

    @property
    def widths(self):
        cfg = walk.plan(self.k, self.d)
        _, groups, R = walk._widths(cfg, self.b)
        w = self.b+(4*self.d+4).bit_length()
        return dict(x=self.d, y=self.d, xl=w, yl=w, star=1, power=cfg.proposal_bits.bit_length(),
                    coins=(groups+2)*R, enable=1, reject=1, negative=1)

    def write(self, c, x, y, xl, yl, star, power, coins, enable, reject, negative):
        t, b = Ops(c), self.b
        cfg = walk.plan(self.k, self.d)
        N, groups, R = walk._widths(cfg, b)
        coin, scale, *factors = chunks(coins, R)
        gap, h, sigma = gap_code(c, x, y, star[0])
        # Delta is represented in units of 2^(-b-1). All arithmetic here
        # is modulo 2^N. The promise places the final value in [0, 2^N).
        delta = t.constant((48-32*cfg.proposal_bits) << (b-5), N)
        for term in (c.allocate(b)+power, c.allocate(b-5)+sigma+h):
            delta = nm._add(c, delta, extend(c, term, N))[0]
        for log in (xl, yl):
            delta = nm._sub(c, delta, extend(c, log, N, True))[0]

        # Compare gap * coin < 2^h floor(2^(R + sigma/64)).
        bound = lookup(c, sigma, R+1, lambda j: walk.up._root(1 << (64*R+j), 6))
        bound = extend(c, bound, R+self.d)
        for j, flag in enumerate(h):
            shift = 1 << j
            bound = nm._mux(c, flag, c.allocate(shift)+bound[:-shift], bound)
        product = c.allocate(R)
        for i, flag in enumerate(gap):
            lo, hi = nm._add(c, product[i:], t.mask(flag, coin))
            product = product[:i]+lo+(hi,)
        good = t.greater(bound, product)
        constant = walk._constant(self.k, cfg.rounds, R)
        good = t.and2(good, t.greater(t.constant(constant, R), scale))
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
