"""Integer certificate for docs/qft/routing/finite-resources.md.

These are precision and recurrence checks, not measured finite gate counts.
The layout is symbolic even at sizes above the asymptotic cutoff.
"""

from dataclasses import dataclass
from fractions import Fraction


SPLIT_BITS = 160
SLAB_BITS = 820
BASE_BITS = 4096
M = 1 << SPLIT_BITS
BASE = 1 << BASE_BITS
GAMMA = Fraction(1, 256)
CALL_CONSTANT = 256
CONTRACTION = Fraction(31, 32)


def positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError("expected a positive integer")
    return value


def ceil_log2(value):
    return (positive(value) - 1).bit_length()


def ceil_div(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Precision:
    """Inverse error bits. A frame pays only for its nonrecursive calls."""

    n: int
    channel_bits: int

    def __post_init__(self):
        positive(self.n)
        positive(self.channel_bits)

    @classmethod
    def for_error(cls, n, epsilon):
        if not isinstance(epsilon, Fraction) or not 0 < epsilon <= Fraction(1, 2):
            raise ValueError("use an exact Fraction in (0, 1/2]")
        return cls(n, ceil_log2(ceil_div(epsilon.denominator, epsilon.numerator)))

    @property
    def frame_bits(self):
        return self.channel_bits + 22 + ceil_div(ceil_log2(self.n**6), 5)

    def local_bits(self, public_slots):
        """Tolerance for one occurrence, counting all reversals and masks."""
        return self.frame_bits + ceil_log2(public_slots)

    def width_bits(self, b):
        """Slot precision for any frame of width b, without counting slots."""
        if positive(b) > self.n:
            raise ValueError("frame wider than its root")
        return self.local_bits(b**(2 if b <= BASE else 10))

    def frame_count_bound(self):
        # 32 / gamma^2 times n^(6/5), rounded up to a power of two
        return 1 << (21 + ceil_div(ceil_log2(self.n**6), 5))


@dataclass(frozen=True)
class Split:
    width: int
    t: int
    w: int
    slabs: int
    u: int

    @property
    def child_caps(self):
        """Pairs (width, multiplicity bound), separately for P and F."""
        return ((self.w, CALL_CONSTANT * M),
                (self.u, CALL_CONSTANT * M**2 * self.t**5 * self.slabs))


def split(b):
    """Public split. The short-interval direct option takes precedence."""
    if positive(b) <= BASE:
        return None
    t = 1 + ceil_log2(2 * b)
    w = b // M
    j = (1 << SLAB_BITS) * t**25
    return Split(b, t, w, j, ceil_div(w, j))


def child_fractions():
    """Upper bounds on child potential, common to frame counts and gates."""
    # Four covers both types and the grid ambient factor. Bound 2^(6/5)
    # from the ceiling on the smaller width by a second factor of four.
    factor = 4 * CALL_CONSTANT / GAMMA**2
    root = 1 << (SPLIT_BITS // 5)
    slab_root = 1 << (SLAB_BITS // 5)
    chunks = factor / root
    slabs = 4 * factor * root**4 / slab_root
    bisect = Fraction(19, 20)
    return {"chunks": chunks, "slabs": slabs,
            "gather": bisect + GAMMA, "action": bisect + 2 * GAMMA}


def verify_constants():
    """Check the fixed recurrence inequalities using integer comparisons."""
    if SPLIT_BITS % 5 or SLAB_BITS % 5:
        raise ArithmeticError("expected exact fifth powers")
    ratios = child_fractions()
    if not (Fraction(3, 4) < Fraction(19, 20)**5
            and ratios["chunks"] + ratios["slabs"] <= CONTRACTION
            and max(ratios["action"], ratios["gather"]) <= CONTRACTION):
        raise ArithmeticError("recursive calls exceed the induction budget")
    # For b > BASE, t >= BASE_BITS + 3 and w >= 2^(t-3-SPLIT_BITS).
    # The ratio of that lower bound to 32 J^2 increases thereafter.
    t = BASE_BITS + 3
    if not (2 * t**50 > (t + 1)**50
            and (1 << (t - 3 - SPLIT_BITS)) >= 32 * ((1 << SLAB_BITS) * t**25)**2):
        raise ArithmeticError("short slabs can fail at the cutoff")
    return ratios


if __name__ == "__main__":
    for name, value in verify_constants().items():
        print(f"{name} <= {value}")
    for n in (10, 1000, 10**6):
        precision = Precision.for_error(n, Fraction(1, 10**6))
        print(f"n={n}: {precision.frame_bits} frame bits, "
              f"{precision.width_bits(n)} slot bits from width alone")
