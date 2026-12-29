"""Capacity-controlled induction in the paper's finite recursive schedule.

The input is a size and rank digits, as supplied by an extraction. Add the
one-line conversion separately for a direct root. Every padded level runs.
One shared phase gradient, including its preparation error, belongs to the
caller. See data/qft_optimized/grid.md and data/qft_optimized/induction.md.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, lru_cache
from math import isqrt

from attrs import frozen
from qualtran import QInt, QUInt
from qualtran.bloqs import arithmetic as ar, basic_gates as bg, mcmt
from snqft.angle_hybrid import table_entry
from snqft.arithmetic import growth_angle_callees
from snqft.grow import GrowWidths
from snqft.reversible import ArithmeticOracle, compile_program

from .. import gap_logs, qft_base, qft_base_qualtran, qft_grid, qft_interface
from ..direct_qft_precision_schedule import ceil_log2
from .boolean import BooleanBloq
from .logs import split
from .paper import ArithmeticAllowance
from .resources import Schedule, gates, retained, toffoli_class
from .walk import copy


@lru_cache(maxsize=128)
def direct_row(n):
    """Fixed-size optimized RRZ induction on the grid's external registers.

    Separate baseline at 1e-3 operator error. This version cannot replace
    a child with a size in superposition. Keep the native shape charge too.
    """
    old, _ = qft_base_qualtran.estimate(n, qft_base.EPSILON)
    shape, rows = qft_interface.costs(n)
    total = old["with_one_line"]+shape+rows
    return dict(n=n, rrz_class=old["rrz_class"], native_class=old["toffoli_class"],
                input_ands=old["input_ands"], shape_budget=shape, row_budget=rows,
                total_class=total, over_rrz=total/old["rrz_class"])


def direct_cost(n):
    return direct_row(n)["total_class"]


@lru_cache(maxsize=128)
def _mask_counts(bits):
    return [0]


@frozen
class AxialRead(BooleanBloq):
    """Rounded arcsin(1/r) in turns, zero for r=0 or r beyond the bound.

    The high/low split is the minimum-AND split used in qft_grid.child.
    Populate masks directly with CNOTs, retaining the read through a kick.
    """
    bound: int
    bits: int

    @property
    def widths(self):
        return dict(gap=self.bound.bit_length(), angle=self.bits)

    def write(self, c, gap, angle):
        cut = len(gap)-split(self.bound, self.bits)[1]
        low = gap_logs._unary(c, gap[:cut])
        high = gap_logs._unary(c, gap[cut:])
        rows = [c.allocate(self.bits) for _ in range((self.bound >> cut)+1)]
        if c.ops is None:
            counts = _mask_counts(self.bits)
            for i in range(len(counts)-1, self.bound+1):
                counts.append(counts[-1]+table_entry(i, self.bits).bit_count())
            c.tally["cx"] += counts[self.bound+1]
        else:
            for i in range(1, self.bound+1):
                word = table_entry(i, self.bits)
                for j, target in enumerate(rows[i >> cut]):
                    if word >> j & 1:
                        c.cx(low[i % len(low)], target)
        if len(high) == 1:
            copy(c, rows[0], angle)
            return
        result = c.allocate(self.bits)
        for mark, row in zip(high, rows):
            for source, target in zip(row, result, strict=True):
                c.ccx(mark, source, target)
        copy(c, result, angle)


@frozen
class YoungStep(Schedule):
    """RRZ ladder without the angle read, including one extra enable AND.

    The externally counted read uses the low bits of the gap. As in the
    old child, charge even the first generator a full ladder step.
    The last counter decrement is paid for even though it is omitted
    to leave -digit for the final negation in Move.
    """
    w: int
    bits: int

    @property
    def widths(self):
        return dict(contents=2*self.w, counter=self.w, enable=1, phase_grad=self.bits)

    def operations(self):
        w = self.w
        yield bg.XGate(), 2
        yield mcmt.And(), 1
        yield mcmt.And().adjoint(), 1
        yield ar.GreaterThan(w, w), 2
        yield bg.CSwap(w), 2
        yield ar.BitwiseNot(QUInt(w)), 4
        yield ar.OutOfPlaceAdder(w), 1
        yield ar.OutOfPlaceAdder(w).adjoint(), 1
        yield bg.CZ(), 1
        yield qft_base_qualtran.ComplementedKick(self.bits, 1), 1
        yield bg.SGate().adjoint(), 1
        yield bg.CYGate(), 1
        yield ar.AddK(QInt(w), -1), 1


@frozen
class GrowTurn(Schedule):
    """RRZ GrowSlot with the level enable in the all-zero test."""
    w: int
    bits: int

    @property
    def widths(self):
        return dict(x=self.w, valid=1, enable=1, angle=self.bits, content=self.w,
                    phase_grad=self.bits)

    def operations(self):
        yield ar.Equals(QUInt(self.w)), 2
        yield ar.Xor(QUInt(self.w)).controlled(), 2
        test = mcmt.MultiAnd((1, 1)+(0,)*self.w)
        yield test, 1
        yield test.adjoint(), 1
        yield qft_base_qualtran.ComplementedKick(self.bits, -1), 1


@dataclass(frozen=True)
class Parts:
    young: int
    growth: int
    control: int
    bits: int
    grow_bits: int
    prior: int
    controlled_h: int

    @property
    def total(self):
        return self.young+self.growth+self.control


@lru_cache(maxsize=8192)
def _schedule(b, bits):
    """Public multiplicities. Inactive levels keep the full cost."""
    if b < 1 or bits < 1:
        raise ValueError("positive capacity and error exponent required")
    eps = Fraction(1, 1 << bits)
    old = qft_grid.child(b, eps)
    if b == 1:
        return old, 0, (), ()
    w, p = (2*b).bit_length(), old.bits
    attempts = turns = pairs = rows = slots = norm = 0
    reads = Counter()
    for lo, hi, k, waves in reversed(qft_grid.level_blocks(b)):
        count = hi-lo+1
        # Each later level uses the whole interval of generator indices.
        bound = min(b-1, (1 << (hi-1).bit_length())-1)
        reads[bound] += count*attempts+waves*count*(count+1)//2
        attempts += count*waves
        turns += count*waves*(lo+hi-2)//2
        pairs += count*k*(k-1)
        rows += count*k
        slots += count*waves*k
        norm += count*waves*(isqrt(k-1)+1)
    assert sum(reads.values()) == turns
    # Keep the packed Young/Mix precision and use the remaining operator
    # error on Grow. Its rotations use the high g wires of the same gradient.
    fixed = 4*(turns+attempts+old.controlled_h)
    remainder = eps-Fraction(fixed, 1 << p)
    g = max(8, ceil_log2(5*norm/remainder))
    assert g <= p and Fraction(5*norm, 1 << g) <= remainder
    young = [(YoungStep(w, p), turns)]
    young.extend((AxialRead(bound, p), count) for bound, count in reads.items())
    growth = [(GrowTurn(w, g), slots)]
    # Separate sums of S^2, S, 1 over the public levels from the arithmetic
    # oracle sizes. Compute and erase the angle cache even for inactive levels.
    for gate, (c2, c1, c0) in growth_angle_callees(2, GrowWidths.of(b, g, w)).items():
        copies = 2*(c2*(pairs+rows)+c1*rows+c0*(b-1))
        if copies:
            growth.append((gate, copies))
    return old, g, tuple(young), tuple(growth)


@lru_cache(maxsize=8192)
def _class(gate):
    if isinstance(gate, AxialRead):
        # No need to populate the public CNOT masks during a split search.
        return split(gate.bound, gate.bits)[0]
    if isinstance(gate, ArithmeticOracle):
        # RRZ's program with identical Boolean simplification, skipping
        # wire allocation. Each AND is erased by its measurement inverse.
        return compile_program(gate.kind, gate.w, gate.b, keep=False).counts["and"]
    return toffoli_class(gates(gate))


@lru_cache(maxsize=32768)
def induction_parts(b, bits):
    old, g, young, growth = _schedule(b, bits)
    result = Parts(sum(_class(gate)*n for gate, n in young),
                   sum(_class(gate)*n for gate, n in growth),
                   old.control, old.bits, g, old.total, old.controlled_h)
    return result


def induction_cost(b, bits):
    return induction_parts(b, bits).total


@frozen
class Induction(Schedule):
    """Resource graph for rank digits to two row words and a partition."""
    b: int
    bits: int

    @property
    def widths(self):
        w = self.b*(2*self.b).bit_length()
        return dict(size=self.b.bit_length(), digits=w, tableaux=2*w, partition=w)

    @cached_property
    def parts(self):
        return induction_parts(self.b, self.bits)

    def operations(self):
        old, _, young, growth = _schedule(self.b, self.bits)
        for gate, count in young:
            if isinstance(gate, AxialRead):
                yield from retained(gate, count)
            else:
                yield gate, count
        yield from growth
        # Keep qft_grid.child's full Mix, enables, reflections, digit and
        # shape updates, row-word and partition allowances. Controlled H
        # contributes fixed rotations outside RRZ's Toffoli-class metric.
        yield ArithmeticAllowance("induction controls and row-word interface", old.control), 1
        if old.controlled_h:
            yield bg.CHadamard(), old.controlled_h
