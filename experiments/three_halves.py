"""Integer schedule for the dyadic three-halves proposal.

The tests exercise public bounds and local layout choices, not a gate synthesis.
"""
from dataclasses import dataclass
from itertools import groupby
from math import isqrt


def root_up(n, degree):
    """Smallest k with k**degree >= n."""
    lo, hi = 0, 1 << ((n.bit_length()+degree-1)//degree)
    while lo + 1 < hi:
        mid = (lo+hi)//2
        if mid**degree < n:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class Scales:
    direct: bool
    rounding: int
    long_row: int
    target: int


def scales(ambient, b):
    if not 1 <= b <= ambient:
        raise ValueError("positive interval within ambient size")
    return Scales(b**8 <= ambient**3,
                  root_up(ambient * b**4, 10),
                  root_up((ambient**7+b*b-1)//(b*b), 10),
                  root_up(ambient**3 * b**2, 10))


def layout(b, m):
    t = 1 + (2*b-1).bit_length()
    w, j = b//m, t**30
    return t, w, j, (w+j-1)//j


def bands(w):
    return tuple((1 << i, w >> i) for i in range(w.bit_length()))


def orientation(ambient, b, first, second):
    """Pass two (height,width) caps in increasing row-band order."""
    z = scales(ambient, b).target
    if second[1] >= z:
        return "HH"
    if first[0] >= z:
        return "VV"
    return "HV"


def slabs(shape, w, u):
    """Pack translated straight slabs in label order, with zero-based cells."""
    for height, width in bands(w):
        start = height-1
        strip = shape[start:start+height]
        if not strip:
            continue
        by_column = height <= width
        cells = [(i, j) for i, length in enumerate(strip, start) for j in range(length)]
        key = int(by_column)
        if by_column:
            cells.sort(key=lambda x: x[1])
        slab = []
        for _, group in groupby(cells, key=lambda x: x[key]):
            item = list(group)
            if len(item) > u:
                raise ValueError("item exceeds secondary capacity")
            if len(slab) + len(item) > u:
                yield start, tuple(slab)
                slab = []
            slab += item
        if slab:
            yield start, tuple(slab)


def corner_cap(ambient, b):
    """Ceil each summand of the plateau argument separately."""
    p = scales(ambient, b)
    l, w = p.rounding, p.long_row
    count = w//l
    return ambient//w + count + isqrt(2*b*count) + 1
