"""Reversible CORDIC rotations for the shared exterior transform.

Words are little endian. Only X, CX, CCX and public (controlled) Ry
instructions are emitted. Public angle constants for the CORDIC accumulator
use rational arithmetic, independent of any quantum input. See
docs/qft/compiler/exterior-angle-compiler.md for the worst-case angular and resource bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import ldexp, pi

if __package__:
    from .reversible_gate_ir import Bit, BooleanBuilder, Circuit, Wire, Word
else:
    from reversible_gate_ir import Bit, BooleanBuilder, Circuit, Wire, Word


@dataclass(frozen=True)
class AngleReport:
    gate_start: int
    gate_stop: int
    bits: int
    guard_precision: int
    iterations: int

    @property
    def gate_count(self):
        return self.gate_stop-self.gate_start

    @property
    def arithmetic_error(self):
        """Uniform operator error to the ideal Ry, before public-angle synthesis."""
        return ldexp(1.5, -self.bits)


def _atan_reciprocal(q, precision):
    # q >= 2. Alternating series, with discarded term <= 2**(-precision).
    return sum((Fraction((-1)**i, (2*i+1)*q**(2*i+1))
                for i in range(precision//2+1)), Fraction(0))


@lru_cache(maxsize=64)
def _angles(steps, precision):
    # Machin's identity. Guard bits keep every normalized angle error
    # below one unit of the integer accumulator, including rounding.
    work = precision+10
    pi_approx = 16*_atan_reciprocal(5, work)-4*_atan_reciprocal(239, work)
    return ((1 << (precision-1)),) + tuple(
        round((1 << (precision+1))*_atan_reciprocal(1 << k, work)/pi_approx)
        for k in range(1, steps))


def _sum(b, x, y, minus):
    """Sum for minus=0, difference for minus=1, modulo 2**len(x)."""
    carry = minus
    result = []
    for i, (a, raw) in enumerate(zip(x, y, strict=True)):
        # Majority(a, raw XOR minus, carry) with one AND.
        diff = b.bxor(b.bxor(a, raw), minus)
        result.append(b.bxor(diff, carry))
        if i+1 < len(x):
            carry = b.bxor(a, b.band(diff, b.bxor(a, carry)))
    return tuple(result)


def _scaled_root(b, x, precision):
    """floor(2**precision * sqrt(x)) by restoring base-four digit pairs."""
    x = (0,)*(2*precision)+x+(0,)*(len(x) % 2)
    root, remainder = (), (0,)
    for i in reversed(range(0, len(x), 2)):
        shifted = x[i:i+2]+remainder
        # After m root bits the remainder fits m+1 bits. A new pair
        # takes it to m+3. Add a sign bit to test the trial subtraction.
        diff = _sum(b, shifted+(0,), (1, 0)+root+(0, 0), 1)
        take = b.bnot(diff[-1])
        if i:
            remainder = b.mux(take, diff[:-2], shifted[:-1])
        root = (take,)+root
    return root


def _compute(b, numerator, denominator, bits):
    if not isinstance(bits, int) or bits < 1:
        raise ValueError("positive number of angle bits required")
    a, d = tuple(numerator), tuple(denominator)
    if not a or not d:
        raise ValueError("nonempty probability words required")
    for bit in a+d:
        b._bit(bit)
    w = max(len(a), len(d))
    a += (0,)*(w-len(a))
    d += (0,)*(w-len(d))
    zero = b.const(0, bits+1)
    if a == d or not any(d):
        return zero, 0, 0
    # The extra bit is the sign of d-a. If a >= d (including 0/0)
    # we output the identity, also for out-of-range failure branches.
    difference = _sum(b, d+(0,), a+(0,), 1)
    active = b.band(b.bnot(difference[-1]), b.any_bits(difference[:-1]))
    if active == 0 or not any(a):
        return (0,)*bits+(active,), 0, 0
    steps = bits+3
    guard = bits+4+steps.bit_length()
    x = _scaled_root(b, a, guard)+(0, 0, 0)
    y = _scaled_root(b, difference[:-1], guard)+(0, 0, 0)
    angle = b.const(0, guard+3)
    for j, increment in enumerate(_angles(steps, guard)):
        sign = y[-1]
        angle = _sum(b, angle, b.const(increment, len(angle)), sign)
        if j+1 == steps:
            break
        # Signed arithmetic right shifts. Both updates read the old pair.
        x, y = (_sum(b, x, y[j:]+(y[-1],)*j, sign),
                _sum(b, y, x[j:]+(x[-1],)*j, b.bnot(sign)))
    rounded = b.add(angle, b.const(1 << (guard-bits-1), len(angle)), len(angle))
    rounded = rounded[guard-bits:]
    # Project back to the first quadrant after rounding. Endpoints
    # A=0 and A=B receive exact public rotations.
    high = b.bor(rounded[bits], b.bnot(b.any_bits(a)))
    valid = b.band(active, b.bnot(rounded[-1]))
    low = b.band(valid, b.bnot(high))
    return tuple(b.band(low, t) for t in rounded[:bits])+(b.band(valid, high),), guard, steps


def xor_probability_angle(circuit: Circuit, numerator: Word, denominator: Word,
                          output: tuple[Wire, ...]) -> AngleReport:
    """XOR j into output, encoding Ry(j*pi/2**bits) with bits=len(output)-1."""
    start = len(circuit.gates)
    numerator, denominator, output = tuple(numerator), tuple(denominator), tuple(output)
    if (not all(isinstance(t, Wire) for t in output) or len(set(output)) != len(output)
            or set(output).intersection(numerator+denominator)):
        raise ValueError("angle output wires must be distinct and separate from inputs")
    b = BooleanBuilder(circuit)
    bits = len(output)-1
    word, guard, steps = _compute(b, numerator, denominator, bits)
    b.copy_then_uncompute(word, output)
    return AngleReport(start, len(circuit.gates), bits, guard, steps)


def rotate_probability(circuit: Circuit, numerator: Word, denominator: Word,
                       target: Wire, *, bits: int = 8, control: Bit = 1) -> AngleReport:
    """Apply Ry(2 acos sqrt(A/B)), with coherent input words and exact cleanup.

    For B=0 or A>=B the action is identity. For A=0<B it is Ry(pi).
    This is a rotation on an arbitrary target, not just a state preparation.
    """
    start = len(circuit.gates)
    numerator, denominator = tuple(numerator), tuple(denominator)
    if not isinstance(target, Wire) or target in numerator+denominator+(control,):
        raise ValueError("rotation target must be a separate wire")
    b = BooleanBuilder(circuit)
    b._bit(control)
    if control == 0:
        return AngleReport(start, start, bits, 0, 0)
    word, guard, steps = _compute(b, numerator, denominator, bits)
    for j, t in enumerate(word):
        circuit.ry(ldexp(pi, j-bits), target, control=b.band(control, t))
    b.uncompute()
    return AngleReport(start, len(circuit.gates), bits, guard, steps)
