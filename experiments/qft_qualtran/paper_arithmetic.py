"""Reversible arithmetic shared by the D^5 exponential and atan schedules."""
from functools import cached_property

from attrs import frozen
from qualtran import QUInt
from qualtran.bloqs.arithmetic import Subtract

from .. import normalized_masses as nm
from .boolean import BooleanBloq, Profile
from .frontier import Ops
from .resources import Schedule
from .walk import copy


@frozen
class MultiplyAdd(BooleanBloq):
    """XOR (value * signed factor + bias) mod 2^w into the target."""

    w: int
    r: int

    def __attrs_post_init__(self):
        if not 1 <= self.r <= self.w:
            raise ValueError("invalid multiplier width")

    @property
    def widths(self):
        return dict(value=self.w, factor=self.r, bias=self.w, result=self.w)

    def write(self, c, value, factor, bias, result):
        acc = bias
        for i, bit in enumerate(factor):
            # A two's complement sign bit has negative place value.
            row = Ops(c).mask(bit, value[:self.w-i])
            step = nm._sub if i == self.r-1 else nm._add
            acc = acc[:i]+step(c, acc[i:], row)[0]
        copy(c, acc, result)

    @cached_property
    def profile(self):
        length = self.w*self.r-self.r*(self.r-1)//2
        sign = self.w-self.r+1
        return Profile(work=3*length+self.r+sign, x=sign+1, cx=8*length+sign,
                       products=2*length, copies=self.w)


@frozen
class Quotient(BooleanBloq):
    """Unsigned floor division with a short quotient and padded denominator.

    For valid inputs the quotient fits r bits and every shifted denominator
    fits w. The XOR oracle is defined on all bit strings.
    """
    w: int
    r: int

    def __attrs_post_init__(self):
        if not 1 <= self.r <= self.w:
            raise ValueError("invalid quotient width")

    @property
    def widths(self):
        return dict(numerator=self.w, denominator=self.w, result=self.r)

    def write(self, c, numerator, denominator, result):
        current = numerator
        for i in reversed(range(self.r)):
            subtrahend = c.allocate(i)+denominator[:self.w-i]
            diff, ge = nm._sub(c, current, subtrahend)
            current = nm._mux(c, ge, diff, current)
            c.copy(ge, result[i])

    @cached_property
    def profile(self):
        return Profile(work=self.r*(4*self.w+1)+self.r*(self.r-1)//2,
                       x=self.r*(self.w+1), cx=12*self.r*self.w,
                       products=2*self.r*self.w, copies=self.r)


@frozen
class ExpMass(Schedule):
    """One node's 16p-term Taylor numerator, mass rounding, and cleanup.

    Biases are public factorial coefficients. Fold the half-denominator
    into the final coefficient. Constant loading affects Cliffords only.
    """
    p: int
    d: int
    bits: int

    @property
    def widths(self):
        return dict(logarithm=self.p+self.p.bit_length()+2, mass=self.bits+2*self.d+2)

    def operations(self):
        terms = 16*self.p
        w = terms*(self.p+terms.bit_length()+2)+terms.bit_length()+4
        # Keep successive numerators until the final division. Reverse
        # after copying the rounded mass or using it as a control.
        yield MultiplyAdd(w, self.widths["logarithm"]), 2*(terms-1)
        yield Quotient(w, self.widths["mass"]), 2


@frozen
class AtanSeries(Schedule):
    """Rational Horner steps of qft_d5_weights._atan, with their inverses.

    a^2 and b^2 have already been computed. Store the successive values
    floor(2^r/(2i+1)) - floor(a^2 value / b^2). The final signed a/b
    multiplication and quadrant adjustment are part of the angle setup fee.
    """
    r: int

    @property
    def widths(self):
        return dict(square=2*self.r+6, denominator=3*self.r+12, value=self.r+2)

    def operations(self):
        w = self.widths["denominator"]
        yield MultiplyAdd(w, self.widths["square"]), 2*self.r
        yield Quotient(w, self.r+2), 2*self.r
        subtract = Subtract(QUInt(self.r+2))
        yield subtract, self.r
        yield subtract.adjoint(), self.r
