"""Exact error certificates for the finite public rotation dictionary.

Only the binary64 angle and the actual controlled word enter the check.
The numerical matrix, reported error and half-word metadata are ignored.
"""

from fractions import Fraction
from math import isfinite, isqrt


def _positive_word(angle, word):
    """Verify the conjugate-pair structure, including physical wire roles."""
    if not isinstance(word, tuple) or len(word) < 2 or len(word) % 2:
        raise ValueError("expected an immutable controlled rotation sandwich")
    for g in word:
        if g.angle is not None or not (
                (g.op == "cx" and g.wires == (0, 1)) or
                (g.op in {"x", "z", "h", "t", "tdg", "s", "sdg"} and g.wires == (1,))):
            raise ValueError("unsupported rotation gate or wire assignment")
    if angle < 0:
        word = tuple(g.inverse() for g in reversed(word))
    n = len(word)//2-1
    if (word[n].op != "cx" or word[-1].op != "cx"
            or any(g.op == "cx" or g.inverse() != word[-2-i]
                   for i, g in enumerate(word[:n]))):
        raise ValueError("invalid controlled rotation sandwich")
    return word


def _root_two(z):
    a, b, c, d = z
    return 2*b, a, 2*d, c


def _active_column(word):
    """Exact first column on control one, with common denominator 2**e.

    Each tuple denotes (a + b sqrt(2)) + i (c + d sqrt(2)). A Hadamard
    or T multiplies the numerator by sqrt(2) and adds a denominator bit.
    """
    u, v, e = (1, 0, 0, 0), (0, 0, 0, 0), 0
    for g in word:
        op = g.op
        a, b, c, d = v
        if op in ("cx", "x"):
            u, v = v, u
        elif op == "z":
            v = -a, -b, -c, -d
        elif op == "s":
            v = -c, -d, a, b
        elif op == "sdg":
            v = c, d, -a, -b
        elif op == "h":
            p, q, r, s = u
            u = _root_two((p+a, q+b, r+c, s+d))
            v = _root_two((p-a, q-b, r-c, s-d))
            e += 1
        elif op in ("t", "tdg"):
            sign = 1 if op == "t" else -1
            u = tuple(2*x for x in u)
            v = _root_two((a-sign*c, b-sign*d, c+sign*a, d+sign*b))
            e += 1
        else:
            raise ValueError("unsupported rotation instruction")
    return u, v, e


def _floor_component(a, b, exponent, bits):
    """floor((a+b sqrt(2)) * 2**(bits-exponent)) via integer roots."""
    up = max(0, bits-exponent)
    a, b = a << up, b << up
    root = isqrt(2*b*b)
    # For nonzero integer b, b sqrt(2) is irrational.
    return (a + (root if b >= 0 else -root-1)) >> max(0, exponent-bits)


def _taylor(x, degree, scale):
    """Integer within 2 of scale*cos(x) or scale*sin(x), for |x| <= 1."""
    term = total = x if degree else Fraction(1)
    square = -x*x
    while True:
        term = term*square/((degree+1)*(degree+2))
        # Taylor through the zero coefficient immediately before this
        # term. Every real sine/cosine derivative has magnitude <= 1.
        if abs(term)*scale <= 1:
            return (total*scale)//1
        total += term
        degree += 2


def _target(angle):
    """Enclose exp(i angle/2) in a complex ball with dyadic radius."""
    x = Fraction.from_float(angle)/2
    k = max(0, x.numerator.bit_length()-x.denominator.bit_length()+1)
    x /= 1 << k
    bits = 128+2*k
    scale = 1 << bits
    c, s = _taylor(x, 0, scale), _taylor(x, 1, scale)
    radius = 3  # 2 sqrt(2) < 3
    for _ in range(k):
        c, s = (c*c-s*s)//scale, (2*c*s)//scale
        # Error d <= 1 before squaring grows by at most 2d+d**2 <= 3d,
        # plus sqrt(2) integer units for the two downward roundings.
        # The radius stays < 4*3**k < scale by construction.
        radius = 3*radius+2
    return c, s, radius, bits


def certified_error(record) -> Fraction:
    """Upper-bound ||U_word - controlled-Ry(record.angle)||_2 exactly.

    Accept either a positive sandwich or its literal negative-angle adjoint.
    Unsupported instructions and malformed controls fail closed. The target
    is the exact binary64 value, before any charge for public angle rounding.
    """
    angle = record.angle
    if not isinstance(angle, float) or not isfinite(angle):
        raise ValueError("a finite binary64 rotation angle is required")
    word = _positive_word(angle, record.controlled_word)
    u, v, e = _active_column(word)
    c, s, radius, bits = _target(abs(angle))
    # On control zero the sandwich is exactly I. On control one it is in
    # SU(2), as is the target, so the column distance is the operator norm.
    # Each of the four real column coordinates is floored within one unit.
    squared = 0
    for (a, b, f, g), goal in ((u, c), (v, s)):
        squared += (_floor_component(a, b, e, bits)-goal)**2
        squared += _floor_component(f, g, e, bits)**2
    distance = isqrt(squared)
    distance += int(distance*distance < squared)
    return min(Fraction(2), Fraction(distance+2+radius, 1 << bits))
