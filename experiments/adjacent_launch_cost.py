"""Clifford+T upper bound for the non-rotation part of adjacent-box walks.

Inputs are sorted coordinate lists with finite lengths, a star bit, exact
padded moment prefixes, and live particle counts. Excludes CORDIC, controlled
rotations, their shared gradient, and wedges. See the gate derivation and
interface in docs/qft/compiler/adjacent-launch-cost.md.
"""

from dataclasses import dataclass, fields
from functools import lru_cache
from math import isqrt

if __package__:
    from .adjacent_boxes import plan
    from .shared_lookup_cost import (
        _greater, _merge_size, _sort_size, _swap, cell_histogram, fixed_read_cost,
    )
else:
    from adjacent_boxes import plan
    from shared_lookup_cost import (
        _greater, _merge_size, _sort_size, _swap, cell_histogram, fixed_read_cost,
    )


@dataclass(frozen=True)
class LaunchCost:
    sources: int
    boundaries: int
    pivots: int
    targets: int
    weighted: int
    flag: int
    misc: int

    @property
    def total(self):
        return sum(vars(self).values())


def _add(w):
    """Out-of-place add, subtract (also compare), including carry/borrow."""
    return 24*w+1


def _mux(w):
    return 18*w


def _mul(a, b):
    """Shift-and-add with b rows, each updating just a bits plus carry."""
    return b*(15*a+_add(a))


def _shorten(width, kept):
    excess = max(0, width-kept)
    levels = excess.bit_length()
    return excess*(20+levels) + 2*levels*_mux(width)


def _fixed(rows, queries, width):
    # Give every read its own table copy. Charge copying and erasure.
    return 2*rows*width + fixed_read_cost(rows, queries, width).total


@lru_cache(maxsize=32768)
def boundary_cost(k, d, prefix_bits, queries, *, method="best"):
    """Strict predecessor, returning rank + both prefix fields, then erasure.

    In a launch, pass three queries per padded particle per list.
    """
    if any(type(i) is not int or i < 1 for i in (k, d, prefix_bits, queries)):
        raise ValueError("positive integer dimensions required")
    f, u = k.bit_length(), 2*prefix_bits+d
    w = f+u
    a, q = 1 << (k-1).bit_length(), 1 << (queries-1).bit_length()
    live = k*(_add(f)+f+1)
    scan = 2*(live + k*queries*(_add(d+1)+15+2+15*w))
    if method == "scan":
        return scan
    # Query first on ties. Dummy query records are inactive. Table records
    # are masked to key zero in their inactive suffix, then padded likewise.
    prep = live + k*(15*d+w) + 2*a + q*(d+2)
    sort = _sort_size(q)*(_greater(d+2)+_swap(d+2)+_swap(w)).total
    merge = _merge_size(a, q)*(_greater(d+3)+_swap(d+3+w)+_swap(w)).total
    route = 2*(prep + sort + merge + (a+q-1)*(2+15*w))
    if method == "merge":
        return route
    if method != "best":
        raise ValueError("unknown boundary method")
    return min(scan, route)


def _affine(w):
    # 100R-64e and 57R-21e in parallel, then select one.
    return 9*_add(w)+_mux(w)


def _half(d, prefix_bits):
    u, w = prefix_bits, prefix_bits+d+7
    return (_add(u)+_add(u+d) + _mul(u, d+1)
            + (d-1).bit_length()*_mux(w)
            + 3*_add(w)+_mux(w)+_affine(w)+4)


def _flag(d, b, w):
    q, h = d+7, b+4+2*w+1
    # ell, sign, near/assigned comparison, and the two affine pieces.
    site = 1+3*_add(q)+_mux(q)+_affine(q)
    # Copy one input of the square so each AND has distinct controls.
    gap = 2*_add(d+1)+_mux(d+1)+d+_mul(d, d)
    bottom = _mul(q, q)+_mul(2*q, 2*d)
    top = b+4+_mul(w, w)+_mul(2*w, b+4)
    return 2*site + gap + bottom + top + 1+2*_mux(h)+_shorten(h, 2*b+6)


@lru_cache(maxsize=65536)
def launch_cell_cost(k, d, particles, angle_bits):
    """One walk on all padded slots in one cell. Includes both directions."""
    cfg = plan(k, d)
    p, b = particles, angle_bits
    if type(p) is not int or not 1 <= p <= k or type(b) is not int or b < 1:
        raise ValueError("expected 1 <= particles <= capacity and positive angle bits")
    f, r, g = k.bit_length(), cfg.rank_bits, cfg.descriptor_bits
    u = b+4*d+f+1  # first prefix field
    w = u+d+7      # weighted mass
    a, launches = 1 << r, 2*cfg.rounds+1  # calls per direction

    source = _fixed(a, p, d)
    boundary = boundary_cost(k, d, u, 3*p)
    pivots = sum(_fixed(1 << j, p, 2*u+d) for j in range(r))
    # Arithmetic forward only. The inverse follows the last controlled use.
    half = _half(d, u)
    full = 2*half+_add(w)
    # Compare a pivot to lo, mid, hi. Choose its half-anchor and add
    # the preceding complete half, clip, and select the star alternative.
    cumulative = 3*(_add(f)+f)+_mux(2*u+d)+half+4*_mux(w)+_add(w)
    split = cumulative+2*_add(w)+_shorten(w, 2*b+6)+2*_mux(w)
    # Three window totals per pair of launches. Both reserve a star mux.
    weighted = 3*full+2*_mux(w)+2*r*split

    # One balanced or boundary angle per public descriptor bit. Geometry,
    # validity predicates, private outcomes, and signal-write controls.
    descriptor = g*(2*(_add(g)+g)+2*(b+1)+32)
    layout = d*(18*g+18)+7*(_add(d+2)+_mux(d+2))
    z = max(f, g)
    controls = 12*(_add(z)+z)+64*18
    # Star-rank XOR, private miss, rejection XOR, negative accepted phase.
    signal = 15*r+2+34
    misc = 2*launches*p*(2*(descriptor+layout+controls)+signal)
    # Per-particle signed zero reflections and conditional output swap.
    misc += p*(2*cfg.rounds*(32*(r+g+3)+8)+17*r+2*(_add(f)+f))

    return LaunchCost(
        sources=2*launches*source,
        boundaries=3*launches*boundary,
        pivots=2*launches*pivots,
        targets=launches*source,
        weighted=2*launches*p*weighted,
        flag=2*launches*p*_flag(d, b, w),
        misc=misc,
    )


def launch_grid_cost(n, chunks, angle_bits):
    """Walk subtotal on a single grouped root, with no charge for rotations."""
    histogram = cell_histogram(n, chunks)
    k, d = 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()
    rows = [(launch_cell_cost(k, d, p, angle_bits), count)
            for p, count in histogram.items()]
    return LaunchCost(*(sum(getattr(row, field.name)*count for row, count in rows)
                        for field in fields(LaunchCost)))
