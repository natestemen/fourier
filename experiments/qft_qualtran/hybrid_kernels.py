"""Finite-width exterior and signed-deletion costs on the paper's event slots.

The inputs to a cell can be a square ribbon or a star with a virtual column.
They need not obey the straight-shape bound on individual gap addresses.
Use d-bit differences throughout, including in a skew diagram. The price
includes the conversion or strip-update charge. Routing to the event,
moving the vertex, and a shared phase gradient belong to the caller.

The fused walk uses its original clean error bound, including the wedges.
The one-round sampler uses its own five guard bits. See the compiler notes
on gap-logs, walk-tradeoff and table-tradeoff. Like the finite-kernel model,
these tables trade asymptotic growth for smaller counts at finite widths.
"""
from functools import cached_property, lru_cache

from attrs import frozen
from qualtran.bloqs.basic_gates import CHadamard

from .. import normalized_masses as nm, qft_table_tradeoff as tables, qft_walk_tradeoff as walk
from .boolean import BooleanBloq, Profile, Tape, chunks
from .frontier import Ops
from .logs import accumulate, term
from .paper import ArithmeticAllowance, Join
from .particle import ParticleWalk
from .resources import Schedule, retained
from .walk import copy


@lru_cache(maxsize=1024)
def _pair_profile(d, frac, w, negative, ends):
    tape = Tape()
    left, right = tape.allocate(d), tape.allocate(d)
    flags = tape.allocate(2)
    sums = tuple(tape.allocate(w) for _ in range(ends))
    tape.start = tape.n
    accumulate(tape, left, right, *flags, sums, (1 << d)-1, frac, w, negative)
    return tape.profile


@frozen
class InterlacedLogs(BooleanBloq):
    """XOR signed log masses, respecting live flags and preserving the nodes.

    Each list has 2k slots in order y0,x0,y1,x1,..., low slot first.
    For a star the leading y slot is blank. The implicit star has log
    zero. For a deletion return only the k x words and subtract log(m),
    where the unchanged strip length m is provided on the event wires.
    A separate caller handles strip changes after the sampler finishes.
    """
    k: int
    d: int
    bits: int
    delete: bool = False

    @property
    def frac(self):
        return self.bits+(2*self.k-1).bit_length()+3

    @property
    def exponent(self):
        return (4*self.d+4).bit_length()

    @property
    def widths(self):
        n = 2*self.k
        count = self.k if self.delete else n
        inputs = dict(nodes=n*self.d, live=n)
        if self.delete:
            inputs["length"] = self.d
        return dict(**inputs, logs=count*(self.bits+self.exponent))

    def write(self, c, nodes, live, logs, length=None, *, skip_pairs=False):
        d, frac = self.d, self.frac
        w, out = frac+self.exponent, self.bits+self.exponent
        bound = (1 << d)-1
        bias = nm._constant(c, 1 << (frac-self.bits-1), w)
        if self.delete:
            bias = nm._sub(c, bias, term(c, length, bound, frac, w, False))[0]
        coords = chunks(nodes, d)
        outputs = range(1, 2*self.k, 2) if self.delete else range(2*self.k)
        sums = dict.fromkeys(outputs, bias)
        if not skip_pairs:
            for j in range(2*self.k):
                for i in range(j):
                    ends = [index for index in (i, j) if index in sums]
                    if ends:
                        words = tuple(sums[z] for z in ends)
                        words = accumulate(c, coords[i], coords[j], live[i], live[j],
                                           words, bound, frac, w, (i-j) % 2 == 0)
                        sums.update(zip(ends, words, strict=True))
        for i, target in zip(outputs, chunks(logs, out), strict=True):
            copy(c, Ops(c).mask(live[i], sums[i][-out:]), target)

    @cached_property
    def profile(self):
        tape = Tape()
        regs = {name: tape.allocate(n) for name, n in self.widths.items()}
        tape.start = tape.n
        self.write(tape, **regs, skip_pairs=True)
        return tape.profile+sum(
            (count*_pair_profile(self.d, self.frac, self.frac+self.exponent, neg, ends)
             for count, neg, ends in self.pairs() if count), Profile())

    def pairs(self):
        k = self.k
        yield k*k, False, 1 if self.delete else 2
        yield (k*(k-1)//2 if self.delete else k*(k-1)), True, 2

    def products(self):
        """Same temporary ANDs without emitting any constant table masks."""
        width = self.frac+self.exponent
        bound = (1 << self.d)-1
        base = sum(n*tables._pair(bound, width, self.exponent, ends, True).ands
                   for n, _, ends in self.pairs())
        if self.delete:
            base += tables._lookup(bound, width, self.exponent)[0].ands+width
        return base+self.widths["logs"]


def _walk_class(k, d, b):
    """Closed count for ParticleWalk, skipping Clifford truth tables.

    Each call to the rank or correction routine has its own predicates.
    The column and row tapes open t+1 times each across 2t+1 launches.
    """
    cfg = walk.plan(k, d)
    n, groups, coin = walk._widths(cfg, b)
    r, length, t = cfg.rank_bits, cfg.proposal_bits, cfg.rounds
    f, l, j = k.bit_length(), length.bit_length(), max(1, (d-1).bit_length())
    w, u = d+b+(4*d+4).bit_length(), 6+(length+8*d+12).bit_length()

    def read(width):
        return (1 << r)-1+k*width

    # The leading-bit scan only copies existing three-bit mantissa digits.
    gap = 5*d+sum(max(d-i, 0) for i in (1, 2, 3))+7
    cdf = u+k*(gap+2*u+2*l+(1 << l)-1+2*(length+1))
    tapes = read(w+1)+cdf+read(w)
    select = k*(length+2)+1+read(length+l)+length*(l+2)+length-1
    correction = (gap+4*n+63+j*(coin+d)+2*coin*d+coin+d+coin+1
                  + groups*(coin+17)+d+3)
    controls = 10*f+2*r*r+32+4*r+(k.bit_count()-1)*(b+1)
    phase = r+length+3+(groups+2)*coin
    return (t+1)*tapes+(2*t+1)*(select+correction+controls)+2*t*phase+f+r


@frozen
class FastCauchy(Schedule):
    """One complete local event. Public capacities include all masked slots."""
    k: int
    d: int
    error_bits: int
    delete: bool = False

    def __attrs_post_init__(self):
        if self.d < 1 or not 1 <= self.k < 1 << self.d or self.error_bits < 1:
            raise ValueError("invalid interlacing capacity, coordinate or tolerance width")

    @property
    def widths(self):
        return dict(corners=2*self.k*self.d, ranks=self.k*self.k.bit_length())

    @cached_property
    def bits(self):
        if self.delete or self.k == 1:
            return max(16, self.error_bits)
        coefficient = walk.error_coefficient(self.k, self.d)
        return max(16, self.k.bit_length()+6, self.error_bits+(coefficient-1).bit_length())

    @cached_property
    def logs(self):
        return InterlacedLogs(self.k, self.d, self.bits+tables.GUARD*self.delete, self.delete)

    @cached_property
    def conversion(self):
        """Choose between dense scans and the paper's compact join schedule."""
        k, d = self.k, self.d
        dense = 128*k*d*(4*k+1)
        n = 1 << (8*k-1).bit_length()
        levels = n.bit_length()-1
        pairs = n*levels*(levels-1)//4+n-1
        network = 32*12*d*(4*pairs+32*n)
        return min(dense, network), network < dense

    def allowances(self):
        k, d, b = self.k, self.d, self.bits
        if self.delete:
            yield "strip endpoint update", 256*k*d
            if k > 1:
                yield "deletion sampler", tables._sampler(k, d, b).ccx
            return
        cost, network = self.conversion
        if not network:
            yield "dense cell conversion", cost
        if k > 1:
            # Signed permutations, rank recovery, uniform digit preparation.
            f = k.bit_length()
            yield "wedge pair", 64*f*k*k+2*k*f*(4*b+12*f+32)
        # The surrounding conversion establishes live tags and routes the
        # star's blank slot. Keep the finite-model allowance for masking.
        yield "log controls", 32*k*(self.logs.frac+self.logs.exponent+d)

    def operations(self):
        k, d = self.k, self.d
        for name, ccx in self.allowances():
            yield ArithmeticAllowance(name, ccx), 1
        if not self.delete and self.conversion[1]:
            yield Join(8*k, 12*d), 32
        # Positive one-by-one interlacings have matrix [1]. Deletion
        # from a single interval also needs no choice of rank.
        if k > 1:
            yield from retained(self.logs, 1)
            if self.delete:
                yield CHadamard(), tables._sampler(k, d, self.bits).ch
            else:
                yield ParticleWalk(k, d, self.bits), k


@lru_cache(maxsize=32768)
def kernel_cost(k, d, error_bits, delete=False):
    """Integer Toffoli class matching FastCauchy under QECGatesCost."""
    slot = FastCauchy(k, d, error_bits, delete)
    total = sum(ccx for _, ccx in slot.allowances())
    if not delete and slot.conversion[1]:
        total += slot.conversion[0]
    if k > 1:
        total += slot.logs.products()
        if not delete:
            total += k*_walk_class(k, d, slot.bits)
    return total
