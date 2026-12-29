"""Qualtran resource graph of the December 2026 manuscript's public recursion.

PaperCall is the entry point. The graph counts all calls, including the
adjoints. ArithmeticAllowance marks analytical leaf charges explicitly.
There is no claim of an executable full transform or a workspace layout.
"""
from collections import Counter
from fractions import Fraction
from functools import cached_property

from attrs import frozen
from qualtran.resource_counting import GateCounts, QECGatesCost

from .. import qft_d5_cost as d5
from ..exterior_resources import precision
from ..qft_recursive_plan import Call, ceil_div, corner_cap
from ..slab_crossover import digit_angles
from .boundary import ScanStep, SortedCopy
from .paper_arithmetic import AtanSeries, ExpMass
from .paper_plan import PROOF_M, call_bits, expand, plan
from .resources import Schedule, retained


@frozen
class ArithmeticAllowance(Schedule):
    """CCX-equivalent engineering allowance, separately identifiable in QEC."""
    name: str
    ccx: int

    @property
    def widths(self):
        return {}

    def my_static_costs(self, cost_key):
        if isinstance(cost_key, QECGatesCost):
            return GateCounts(toffoli=self.ccx)
        return super().my_static_costs(cost_key)


@frozen
class Join(Schedule):
    """Return a sorted copy, propagate fields, then erase the sorted copy."""
    records: int
    width: int

    @property
    def widths(self):
        return dict(records=self.records*self.width)

    def operations(self):
        size = 1 << (self.records-1).bit_length()
        yield from retained(SortedCopy(size, self.width, compact=True), 1)
        yield from retained(ScanStep(self.width), 16*size)

    def my_static_costs(self, cost_key):
        if cost_key == QECGatesCost():
            # Same vector as operations(), without allocating a comparator
            # tape for every distinct arithmetic width in the large sweep.
            w = self.width
            size = 1 << (self.records-1).bit_length()
            pairs = SortedCopy(size, w).pairs
            swaps = 2*w*pairs
            ands = swaps+32*w*size
            cliffords = 2*w*size+2*pairs*(17*w-9)+16*size*24*w
            return GateCounts(and_bloq=ands, cswap=swaps, measurement=ands, clifford=cliffords)
        return super().my_static_costs(cost_key)


@frozen
class Angle(Schedule):
    """Price the Horner circuit explicitly, retaining the setup allowance."""
    w: int
    bits: int
    kick: int

    @property
    def widths(self):
        return dict(masses=2*self.w, target=1)

    def operations(self):
        r = self.bits+8
        span = 3*r+12
        replaced = 2*r*(2*d5.arithmetic(span, 2*r+6)+4*span)
        setup = d5.rotation_work(self.w, self.bits, self.kick, True)-replaced
        yield ArithmeticAllowance("angle setup and finish", setup), 1
        yield AtanSeries(r), 1


def separate_joins(records, width):
    """The count of each join is attached to its own Qualtran edge."""
    return 0


@frozen
class Cauchy(Schedule):
    """Common padded exterior or signed-deletion slot from circuits.tex."""
    k: int
    d: int
    error_bits: int
    delete: bool = False

    @property
    def widths(self):
        return dict(corners=2*self.k*self.d, ranks=self.k*self.k.bit_length())

    def operations(self):
        k, d = self.k, self.d
        tol = Fraction(1, 1 << self.error_bits)
        spec = precision(k, d, tol)
        w = spec.mass_bits+2*d+k.bit_length()+2
        prices = d5.components(k, d, tol, self.delete, "d5_atan", separate_joins)
        yield ArithmeticAllowance("dyadic moments", prices.moments), 1
        yield ExpMass(spec.order, d, spec.mass_bits), 2*k
        rotations = 2*k if self.delete else (4*spec.rounds+2)*(d+2)*k
        yield Angle(w, spec.angle_bits, prices.kick), rotations
        yield ArithmeticAllowance("signal arithmetic", prices.other), 1
        # Four partners per scale. Form the weights and erase them.
        yield Join(4*k, 4*d+2*(2*k).bit_length()+12), 8*(d-1)
        if self.delete:
            yield ArithmeticAllowance("strip endpoint update", 256*k*d), 1
            return
        launches = 4*spec.rounds+2
        width = w+4*d+16
        # Tree construction, descriptor sums, fixed levels and membership.
        yield Join(2*k, width), 2*(d+1)+8*launches
        yield Join(2*k*(d+1)+2*k, width), 8*launches
        yield Join(3*k, width), 8*launches*d
        yield Join(4*k, 8*d+16), 32*(k.bit_length()+1)
        yield Join(8*k, 12*d), 32
        yield angle(d, prices.kick), 2*k*k.bit_length()


def angle(d, bits):
    return Angle(d, bits+4, bits+8)


def route(bank, events, request, d):
    """Route intervals in groups as in the routing lemma. Include the last group."""
    bank = max(bank, request)
    group = 1 << ((bank//request).bit_length()-1)
    groups = ceil_div(events, group)
    active, span = bank, group
    calls = Counter()
    while span:
        rows = span*request
        calls[Join(active+rows, 16*d)] += 8*groups*(group//span)
        active, span = rows, span//2
    return groups*group, calls


def batch(records, events, k, d):
    """Generate descriptions from saved shapes and route a batch of events."""
    leaves, calls = route(4*records+events, events, 4*k+1, d)
    calls[Join(records+events, 16*d)] += 32
    return leaves, calls


@frozen
class Region(Schedule):
    """One pair of Fourier regions or all visits of an ordinary merge."""
    records: int
    events: int
    deletions: int
    k: int
    d: int
    ribbon: bool = False

    @property
    def widths(self):
        return dict(word=self.records*16*self.d)

    @cached_property
    def phases(self):
        return (batch(self.records, self.events, self.k, self.d),
                batch(self.records, self.deletions, self.k, self.d))

    @property
    def slots(self):
        # Reserve both directions of each selected operation, including idle slots.
        return 2*sum(leaves for leaves, _ in self.phases)

    def operations(self):
        for _, calls in self.phases:
            yield from calls.items()
        yield Join(self.records, 12*self.d), 512+64*self.d

    def kernels(self, bits):
        crossings, deletions = self.phases
        yield self, 1
        yield Cauchy(2*self.k if self.ribbon else self.k, self.d, bits), 2*crossings[0]
        yield Cauchy(self.k, self.d, bits, True), 2*deletions[0]
        if not self.ribbon:
            yield ArithmeticAllowance("moving vertex", 256*self.k*self.d), crossings[0]


def ordinary(merge, d):
    # At each visit the sum of occupied lengths is at most one block width.
    slots = merge.visits*merge.width
    return Region(8*slots+merge.ribbons, merge.ribbons, 2*slots, merge.cap, d, True)


def fourier_region(b, blocks):
    # Band lemma for the two triangular regions. Two boundaries per
    # region, on both axes, and the telescoping moving-vertex walk.
    cells = 6*blocks*b
    return Region(8*b+cells, 3*cells+4*b, 8*b, corner_cap(b), (2*b+2).bit_length())


@frozen
class PaperCall(Schedule):
    call: Call
    m: int
    bits: int

    @property
    def widths(self):
        c = self.call
        w = c.b*(2*(c.area or c.b)+2).bit_length()
        if c.op == "F":
            return dict(size=c.b.bit_length(), permutation=w, tableaux=2*w)
        if c.op == "P":
            return dict(permutation=w, boxes=2*w)
        return dict(boxes=2*w)

    @cached_property
    def node(self):
        return expand(self.call, self.m)

    @cached_property
    def regions(self):
        _, _, blocks, ex = self.node
        if ex:
            d = (2*self.call.area+2).bit_length()
            return ((ordinary(ex.primary, d), 1), (ordinary(ex.active, d), len(ex.pieces)))
        if self.call.op == "F" and blocks:
            return ((fourier_region(self.call.b, blocks), 1),)
        return ()

    @cached_property
    def digits(self):
        # Each extraction contains one uniform permutation or its inverse.
        return sum(digit_angles(c.b)*count for c, count in self.node[0] if c.op == "F")

    @cached_property
    def slots(self):
        _, switches, blocks, ex = self.node
        if self.call.op == "F" and not blocks:
            return 1
        count = self.digits+switches+sum(region.slots*t for region, t in self.regions)
        if ex:
            count += ex.rectangles+4*blocks*ex.primary.width*len(ex.pieces)
        return max(1, count)

    @property
    def slot_bits(self):
        return self.bits+(self.slots-1).bit_length()

    def local(self):
        op, b, n = self.call.op, self.call.b, self.call.area
        children, switches, blocks, ex = self.node
        d = (2*(n or b)+2).bit_length()
        bits = self.slot_bits
        if b == 1:
            return
        if op == "F" and not blocks:
            # One-column construction of the cut lemma. Each of the b
            # columns visits b rows. Divide the single base slot internally.
            yield Cauchy(corner_cap(b), d, bits+(b*b-1).bit_length()), b*b
            yield Join(4*b, 12*d), 16
            return
        if switches:
            yield Angle(2*d+4, bits+8, bits+12), switches
            yield ArithmeticAllowance("Young controls", 32*d), switches
        if op == "P":
            if children:
                size = b+(b % 2)
                rounds = b.bit_length()
                yield Join(2*size, 7*d), rounds+6
                yield ArithmeticAllowance("cycle controls", 64*size*d*(rounds+1)), 1
                yield Join(4*b, 8*d), 16
            else:
                yield ArithmeticAllowance("direct permutation controls", 12*d*b*b), 1
        if blocks:
            # Charge the full saved word at every extraction rank. This
            # also covers initial relabeling and both restoration directions.
            extractions = sum(t for c, t in children if c.op == "F")
            yield Join(4*b, 12*d), 24*(extractions+4)
            if self.digits:
                yield angle(d, bits), self.digits
        for region, copies in self.regions:
            if copies:
                for child, count in region.kernels(bits):
                    yield child, count*copies
        if ex and ex.pieces:
            k = corner_cap(n)
            # V_AB dagger and V_BA, plus all four conversions of the real
            # pieces. Active merges were charged above at the smaller cap.
            yield Cauchy(k, d, bits), ex.rectangles
            yield ArithmeticAllowance("virtual transport", 512*d*k), ex.rectangles
            boxes = blocks*ex.primary.width
            yield Cauchy(ex.primary.cap, d, bits, True), 4*boxes*len(ex.pieces)
            yield Join(4*boxes, 12*d), 16*len(ex.pieces)
            yield ArithmeticAllowance("suffix and pending signs",
                                      d*ex.ell*(256*k*len(ex.pieces)+64*sum(ex.pieces))), 1

    def operations(self):
        for child, count in self.node[0]:
            yield PaperCall(child, self.m, self.bits), count
        yield from self.local()


def root_call(n, m=PROOF_M):
    _, counts, _ = plan(n, m)
    return PaperCall(Call("F", n), m, call_bits(n, sum(counts.values()), m))
