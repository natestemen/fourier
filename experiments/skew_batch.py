"""Exact small-instance witness for the batched signed skew-vector proposal.

Coordinates are directional contents z = sign * content. The arithmetic is
rational and the reference enumerates histories, not quantum gates. The
large public schedule can be exercised without enumerating absent proposals.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import prod, sqrt
from itertools import groupby

import numpy as np


def intervals(d):
    """Maximal integer chains, ascending in directional content."""
    if tuple(sorted(set(d))) != tuple(d):
        raise ValueError("need increasing distinct directional contents")
    result = []
    for _, pairs in groupby(enumerate(d), lambda p: p[1]-p[0]):
        g = [x for _, x in pairs]
        result.append((g[0], g[-1]))
    return tuple(result)


def raw(chains, q):
    """First weight with a possible zero predecessor factor omitted."""
    return prod(F(abs(u+1-q), max(1, abs(l-q))) for l, u in chains)


def exact_weight(d, q):
    """Literal one-box formula. Return zero for illegal choices."""
    if q not in d:
        return F(0)
    return prod((F(p-q+1, p-q) for p in d if p != q), start=F(1))


def batch_size(m, bits):
    if min(m, bits) < 1:
        raise ValueError("positive capacity and offset width required")
    t = 1
    while 8*bits*(t+1)**3 <= m:
        t += 1
    return t


def batches(h, t):
    """Public number of calls including the half-length tail."""
    return h//t + t.bit_length()+2


def residue(s, p):
    """Residue at p of the +1 shifted rational function of earlier labels."""
    return prod((F(p-x+1, p-x) for x in s if x != p), start=F(1))


def offset_weight(delta, bits):
    return F(1, 1 << (delta.bit_length()-1)) if 0 < delta < 1 << bits else F(0)


@dataclass
class Batch:
    d: tuple
    m: int
    bits: int
    # A test can force a larger T to stress the local envelope inequalities.
    width: int | None = None

    def __post_init__(self):
        self.chains = intervals(self.d)
        k = len(self.d)
        if not k or len(self.chains) > self.m or self.d[-1]-self.d[0] >= 1 << self.bits:
            raise ValueError("strip exceeds public bounds")
        self.T = self.width if self.width is not None else batch_size(self.m, self.bits)
        self.t = min(self.T, max(1, k//2))
        self.C = F(self.T*k, self.m)
        self.heavy = {}
        self.base = {}
        for l, u in self.chains:
            w = raw(self.chains, l)
            if 4*w >= self.C:
                self.heavy[l] = u
            else:
                self.base[l] = w
        self.raw = {q: raw(self.chains, q) for q in self.d}

    def active(self, s, q):
        """Update a raw table entry by the selected prefix."""
        if q in s or q not in self.raw or (q-1 in self.raw and q-1 not in s):
            return F(0)
        return self.raw[q]*prod(F(p-q, p-q+1) for p in s if p != q-1)

    def heads(self, s):
        """One live register per heavy chain, after consuming s."""
        for l, u in self.heavy.items():
            q = l + sum(l <= p <= u for p in s)
            if q <= u:
                yield q

    def update_heads(self, table, s, p):
        """One multiplicative update everywhere except the one moving chain."""
        result = {}
        for q, w in table.items():
            if q != p:
                result[q] = w*F(p-q, p-q+1)
            elif p+1 in self.raw:
                # p+1 stays in this chain since chains are maximal.
                result[p+1] = self.raw[p+1]*prod(F(v-p-1, v-p) for v in s)
        return result

    def sources(self, s, q):
        """Numerators for heavy, baseline and each previous offset parent."""
        return (self.active(s, q) if q in self.heads(s) else F(0),
                self.base.get(q, F(0)),
                *(2*self.C*residue(s, p)*offset_weight(q-p, self.bits) for p in s))

    def normalizer(self, s):
        return (sum(self.active(s, q) for q in self.heads(s)) + sum(self.base.values())
                + 2*self.C*len(s)*self.bits)

    def histories(self):
        """Only true prefixes, keeping the *unconditional* proposal law."""
        def visit(s, p, q):
            if len(s) == self.t:
                yield s, p, q
                return
            den = self.normalizer(s)
            for x in self.d:
                a = self.active(s, x)
                if a:
                    e = sum(self.sources(s, x))
                    yield from visit(s+(x,), p*a/(len(self.d)-len(s)), q*e/den)
        yield from visit((), F(1), F(1))

    def check_amplification(self):
        """One signed Grover step, retaining rejected proposals as a single direction.

        This needs the public bound on T. The uniform threshold is a proof
        device. Individual tiny inputs may permit a larger T.
        """
        a = []
        want = []
        success = F(0)
        for word, p, q in self.histories():
            if p > 4*q:
                raise ValueError("trial width exceeds the one-round envelope")
            # Conditional erasure of source tags by a Householder taking
            # their normalized amplitude vector to the first basis state.
            amplitude = 1.
            for j, x in enumerate(word):
                s = word[:j]
                v = np.sqrt(np.array(self.sources(s, x), float)/float(self.normalizer(s)))
                e0 = np.zeros(len(v))
                e0[0] = 1
                delta = v/np.linalg.norm(v)-e0
                if np.linalg.norm(delta) > 1e-14:
                    delta /= np.linalg.norm(delta)
                    v -= 2*delta*np.dot(delta, v)
                assert np.linalg.norm(v[1:]) < 1e-12
                amplitude *= v[0]
            a.append(amplitude*sqrt(p/(4*q)))
            want.append(sqrt(p))
            success += p/4
        assert success == F(1, 4)
        launch = np.array(a+[sqrt(1-success)])
        # Reflect good amplitudes, then about the physical launch.
        state = launch.copy()
        state[:-1] *= -1
        state = 2*np.dot(launch, state)*launch-state
        return float(np.linalg.norm(state-np.array(want+[0.])))


def signed_coeff(contents, sign, width):
    """Concatenate directional batches, keeping phase in physical contents."""
    if sign not in (-1, 1) or width < 1:
        raise ValueError("invalid sign or width")
    labels = tuple(sign*x for x in contents)
    d = tuple(sorted(labels))
    if not d:
        return 1.
    bits = max(1, (d[-1]-d[0]).bit_length())
    p, phase = F(1), 1
    while d:
        b = Batch(d, len(d), bits, width)
        s = ()
        for x in labels[:b.t]:
            a = b.active(s, x)
            if not a:
                return 0.
            p *= a/(len(d)-len(s))
            phase *= sign**sum(sign*y < sign*x for y in d if y not in s)
            s += (x,)
        d = tuple(y for y in d if y not in s)
        labels = labels[b.t:]
    return phase*sqrt(p)
