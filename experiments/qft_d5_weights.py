"""Integer reference for the one-sort and short-divisor mass algorithm.

Use fixed-point floors throughout, including signed Horner divisions. This
models values and record order. The circuit costs use public capacities.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from math import isqrt

from .exterior_resources import _exp_round


def log_series(a, b, p):
    """p fractional bits for log((b+a)/(b-a)) with 0 <= 3a <= b."""
    if not 0 <= 3*a <= b or b < 1:
        raise ValueError("logarithm argument outside contracted interval")
    value = 0
    for i in reversed(range(p)):
        value = (2 << p)//(2*i+1) + (value*a*a)//(b*b)
    return (value*a)//b


@lru_cache(maxsize=128)
def log_two(p):
    return log_series(1, 3, p)


def box(c, moments, p):
    """Logarithm of a dyadic box contribution in signed units of 2**-p."""
    if abs(c) < 3 or len(moments) != p+1:
        raise ValueError("bad centered distance or moment order")
    r = abs(c).bit_length()-1
    unit = 1 << r
    log = (r-1)*log_two(p) + log_series(abs(c)-unit, abs(c)+unit, p)
    h = 0
    for i in range(p, 0, -1):
        h = ((moments[i] << p)+i*h)//(i*c)
    return moments[0]*log-h


def log_words(x, y, d, p):
    """Sort sources before requests, then form powers in segment order."""
    nodes = tuple(x)+tuple(y)
    if len(set(nodes)) != len(nodes) or any(a < 0 or a >= 1 << d for a in nodes):
        raise ValueError("coordinates must be distinct d-bit integers")
    charges = (-1,)*len(x)+(1,)*len(y)
    sums = [0]*len(nodes)
    for level in range(d-1):
        w = 1 << level
        for offset in (-3, -2, 2, 3):
            records = []
            for pos, a in enumerate(nodes):
                index = a//w
                records.append((index, False, pos))
                other = index-offset
                if abs(index//2-other//2) == 1:
                    records.append((other, True, pos))
            for _, group in groupby(sorted(records), key=lambda row: row[0]):
                moments = [0]*(p+1)
                occupied = False
                for _, target, pos in group:
                    u = 2*(nodes[pos] % w)+1-w
                    if not target:
                        occupied = True
                        value = charges[pos]
                        for i in range(p+1):
                            moments[i] += value
                            if i < p:
                                value *= u
                    elif occupied:
                        sums[pos] += box(2*offset*w+u, moments, p)
    return tuple(-v*charge for v, charge in zip(sums, charges, strict=True))


def masses(x, y, d, spec):
    """Squared residues including the common-denominator exponential."""
    words = tuple(_exp_round(log, spec.order, spec.mass_bits)
                  for log in log_words(x, y, d, spec.order))
    return words[:len(x)], words[len(x):]


def error_bounds(k, d, spec):
    """Absolute log error and mass error before the final nearest rounding."""
    p = spec.order
    log = Fraction(4*d*(2*k)*(4*d+24), 1 << p)
    before_round = (1 << (2*d+1))*log + Fraction(1, 1 << p)
    return log, before_round


def _atan(a, b, r):
    """Fixed-point arctan at a rational argument of magnitude at most 1/2."""
    if b <= 0 or 2*abs(a) > b:
        raise ValueError("arctan argument outside contracted interval")
    value = 0
    for i in reversed(range(r)):
        value = (1 << r)//(2*i+1) - (a*a*value)//(b*b)
    return (a*value)//b


def probability_angle(a, b, bits):
    """Guarded angle in quarter turns. Zero/zero defaults to identity."""
    if min(a, b) < 0 or bits < 1:
        raise ValueError("invalid mass or precision")
    if not a or not b:
        return (1 << bits) if b else 0
    r = bits+8
    unit = 1 << r
    x = isqrt((min(a, b) << (2*r))//max(a, b))
    quarter_pi = _atan(1, 2, r)+_atan(1, 3, r)
    angle = (_atan(x, unit, r) if 2*x <= unit
             else quarter_pi+_atan(x-unit, x+unit, r))
    if a < b:
        angle = 2*quarter_pi-angle
    return ((angle << bits)+quarter_pi)//(2*quarter_pi)


def depth_reads(coordinates, masses, d, requests):
    """Reference for a simultaneous bit step, including empty prefixes.

    Each request is (fixed prefix length, full partner coordinate, current
    output word). A response is either a prescribed bit or two masses.
    The current target bit is never used as part of its own address.
    """
    rows = list(zip(coordinates, masses, strict=True))
    requests = tuple(requests)
    for depth in range(1, d+1):
        table = {}
        for a, mass in rows:
            key = a >> (d-depth)
            table[key] = table.get(key, 0)+mass
        results = []
        for fixed, partner, word in requests:
            if depth <= fixed:
                results.append((partner >> (d-depth)) & 1)
            else:
                first = (word >> (d-depth+1)) << 1
                results.append((table.get(first, 0), table.get(first+1, 0)))
        yield tuple(results)
