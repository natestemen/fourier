"""Component budgets for the fifth-power construction in hexagon/circuits.tex.

The archived backend stays available for direct paired comparisons. See
data/qft_d5/README.md for the arithmetic and rotation assumptions.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .direct_qft_precision_schedule import ceil_log2
from .exterior_resources import precision
from .qft_d5_weights import error_bounds

MODES = ("d5", "d5_short", "d5_atan")


def arithmetic(w, r):
    """Same schoolbook convention as in the old square-word price."""
    return 12*w*r


@lru_cache(maxsize=8192)
def moment_work(k, d, p, join):
    """All offsets, scans, rational log and short-divisor steps, then undo."""
    f, g = (2*k).bit_length(), p.bit_length()
    # Four offsets at each nontrivial width. A sorted slot can contain
    # either a source or a request. Budget both operations on every slot.
    records = 4*k
    sorting = 4*(d-1)*join(records, 4*d+2*f+12)
    work = 0
    for level in range(d-1):
        u = level+2
        c = level+4
        # Sum widths over i=1..p. U_i = i*level+f+4 signed bits.
        powers = level*p*(p+1)//2+p*(f+4)
        horner = powers+p*(p+g+6)
        # Segmented prefix sum/reset and output copies include moment zero.
        source = arithmetic(powers, u)+8*(powers+f+4)
        division = (arithmetic(horner, g)+arithmetic(horner, c+g+1)
                    + p*arithmetic(c, g)+4*horner)
        # z in [1,2), evaluate 2*atanh((z-1)/(z+1)) with p bits.
        # Two short squared factors, one product and one quotient per term.
        acc = p+2*(c+1)+6
        log = (2*arithmetic(c+1, c+1)+p*(2*arithmetic(acc, 2*(c+1))+4*acc)
               + 2*arithmetic(acc, c+1)+arithmetic(acc, f)+16*acc)
        work += 4*records*(source+division+log)
    # A join already includes its reversal. Arithmetic and copied answers
    # are reversed before releasing the switches. Include final log erasure.
    return 2*(sorting+2*work)


def exp_legacy(k, p):
    """Unchanged 16p-term common-denominator exponential budget."""
    width = 32*p*(p+(16*p).bit_length()+4)
    return 2*(2*k)*16*p*8*arithmetic(width, width)


def exp_short(k, d, p, bits):
    """Same exact Taylor numerator, exploiting the short logarithm factor."""
    m = 16*p
    # Each successive numerator has one new factor of p+O(log p) bits.
    # Per-term coefficients are public constants. The denominator is fixed.
    factor = p+p.bit_length()+2
    width = m*(p+m.bit_length()+2)+m.bit_length()+4
    horner = (m-1)*(arithmetic(width, factor)+4*width)
    # Interlacing bounds the rounded quotient by 2**(bits+2*d)+1.
    # Use one shifted public denominator subtraction per possible output bit.
    rounding = arithmetic(width, bits+2*d+2)+4*width
    return 2*(2*k)*(horner+rounding)


def rotation_work(w, bits, kick, atan):
    """Either the archive's CORDIC or the manuscript's rational arctan."""
    if not atan:
        return 64*(2*w+2*kick+16)**2
    r = bits+8
    # Ratio, integer square root, reduction, two rational factors,
    # one product/division per Horner step. atan(1/2)+atan(1/3) is public.
    span = 3*r+12
    setup = 4*arithmetic(w+2*r+4, w+2*r+4)+2*arithmetic(r+3, r+3)
    steps = r*(2*arithmetic(span, 2*r+6)+4*span)
    finish = 2*arithmetic(span, r+3)+arithmetic(span+kick, r+3)+32*span
    return 2*(setup+steps+finish)+4*kick+24


@dataclass(frozen=True)
class Parts:
    moments: int
    exponential: int
    reads: int
    rotations: int
    other: int
    kick: int

    @property
    def gates(self):
        return self.moments+self.exponential+self.reads+self.rotations+self.other


@lru_cache(maxsize=32768)
def components(k, d, tolerance, deletion, mode, join):
    """One full-capacity cell or one strip deletion. Wedge digits are extra."""
    if mode not in MODES:
        raise ValueError("unknown fifth-power implementation")
    spec = precision(k, d, tolerance)
    p, b = spec.order, spec.angle_bits
    log, before = error_bounds(k, d, spec)
    assert log < Fraction(1, 4) and before < Fraction(1, 1 << (spec.mass_bits+2))
    kick = max(b+4, ceil_log2(4/spec.synthesis_per_slot))
    w = spec.mass_bits+2*d+k.bit_length()+2
    rotation = rotation_work(w, b, kick, mode == "d5_atan")
    moments = moment_work(k, d, p, join)
    exp = exp_legacy(k, p) if mode == "d5" else exp_short(k, d, p, spec.mass_bits)
    if deletion:
        return Parts(moments, exp, 0, 2*k*rotation, 2*k*64*w, kick)
    launches = 4*spec.rounds+2
    width = w+4*d+16
    # A variable-depth join for the two descriptor totals, then one
    # fixed-depth join per coordinate bit. Both children are requested.
    build = 2*(d+1)*join(2*k, width)
    totals = join(2*k*(d+1)+2*k, width)
    fixed = d*join(3*k, width)
    membership = join(2*k, width)
    reads = build+8*launches*(totals+fixed+membership)
    gates = launches*(d+2)*k
    wedge = 32*(k.bit_length()+1)*join(4*k, 8*d+16)
    return Parts(moments, exp, reads, gates*rotation, gates*128*w+wedge, kick)
