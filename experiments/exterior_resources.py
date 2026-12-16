"""Integer reference for docs/qft/compiler/exterior-resources.md.

The arithmetic below models active nodes only. The proof gives the padded
reversible schedule. Python's dictionaries stand in for its batched merges.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import factorial


@dataclass(frozen=True)
class ExteriorPrecision:
    rounds: int
    angle_bits: int
    mass_bits: int
    order: int
    arithmetic: Fraction
    slots: int
    synthesis_per_slot: Fraction
    log_error: Fraction
    pre_rounding_error: Fraction


def precision(capacity: int, width: int, error: Fraction) -> ExteriorPrecision:
    """Equation (2) and the rational bound on mass error before final rounding."""
    error = Fraction(error)
    if capacity < 1 or width < 1 or not 0 < error <= Fraction(1, 2):
        raise ValueError("positive capacity and width, and 0 < error <= 1/2 required")
    k, d = capacity, width
    t = 4 * (1 << (4*d + 3).bit_length())
    f = k.bit_length()
    coefficient = 8*k*(d+1)*(8*t+2) + 4*k*f
    target = 2*coefficient / error
    b = max(8, ((target.numerator - 1) // target.denominator).bit_length())
    bits = b + 2*d + 4
    p = bits + 4*d + (2*k).bit_length() + 2*d.bit_length() + 16
    slots = k*(b+1)*((4*t+2)*(d+1) + 2*f)
    delta = Fraction(4*d*(2*k)*(d+6), 1 << p)
    return ExteriorPrecision(t, b, bits, p, Fraction(coefficient, 1 << b),
                             slots, error / (2*slots), delta,
                             (1 << (2*d+1))*delta + Fraction(1, 1 << p))


def _log_series(a: int, f: int, p: int) -> Fraction:
    """Twice the first p terms of atanh(a/f) over one integer denominator."""
    if a == 0:
        return Fraction(0)
    den = factorial(2*p) * f**(2*p)
    numerator, top, bottom = 0, a, f
    for i in range(p):
        numerator += 2 * top * (den // ((2*i+1)*bottom))
        top *= a*a
        bottom *= f*f
    return Fraction(numerator, den)


def _box(c: int, moments: list[int], log_two: Fraction) -> int:
    """One floor to p fractional bits after combining both logarithms and moments."""
    p = len(moments) - 1
    r = abs(c).bit_length() - 1
    base = 1 << r
    logarithm = (r-1)*log_two + _log_series(abs(c)-base, abs(c)+base, p)
    den = factorial(p) * abs(c)**p
    numerator, power = 0, c
    for i in range(1, p+1):
        numerator += moments[i] * (den // (i*power))
        power *= c
    result = moments[0]*logarithm - Fraction(numerator, den)
    return (result.numerator << p) // result.denominator


def _exp_round(log_word: int, p: int, bits: int) -> int:
    """Taylor numerator evaluated by Horner, then nearest mass word."""
    m = 16*p
    # At degree i the coefficient has numerator m!/i! on denominator m!.
    value = coefficient = m
    for i in range(m-2, -1, -1):
        coefficient *= i+1
        value = value*log_word + (coefficient << (p*(m-1-i)))
    denominator = coefficient << (p*(m-1)-bits)
    return (value + denominator//2) // denominator


def integer_masses(x, y, width: int, plan: ExteriorPrecision):
    """Evaluate squared row and finite column weights in units of 2^-mass_bits."""
    x, y = tuple(x), tuple(y)
    charges = {**dict.fromkeys(x, -1), **dict.fromkeys(y, 1)}
    p = plan.order
    logs = dict.fromkeys(charges, 0)
    log_two = _log_series(1, 3, p)
    for level in range(width - 1):
        w = 1 << level
        boxes = {}
        for s, charge in charges.items():
            centered = 2*(s % w) + 1-w
            moments = boxes.setdefault(s // w, [0]*(p+1))
            term = charge
            for i in range(p+1):
                moments[i] += term
                term *= centered
        for a in charges:
            index = a // w
            for j in (-3, -2, 2, 3):
                other = index-j
                if other not in boxes or abs(index//2 - other//2) != 1:
                    continue
                c = 2*j*w + 2*(a % w) + 1-w
                logs[a] += _box(c, boxes[other], log_two)
    words = {a: _exp_round(-charges[a]*value, p, plan.mass_bits)
             for a, value in logs.items()}
    return tuple(words[a] for a in x), tuple(words[a] for a in y)
