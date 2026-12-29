"""Integer Toffoli-class counts without building the public Clifford masks.

Each table lookup has a stepwise AND count. Use its breakpoints to sum
batches of rank pairs. Keep all cross-batch arithmetic in Python integers.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .. import qft_table_tradeoff as tables
from ..stream_masses import _alignment, _limit


def read_breaks(bound, width):
    """All possible changes of the minimum-AND split, including bit lengths."""
    for a in range(1, bound.bit_length()+1):
        start, stop = 1 << (a-1), min(1 << a, bound+1)
        ceiling = tables._read(stop-1, width).ands
        # A split using h high bits already marks 2^(h-1)+1 rows
        # at start. Reject it only if that minimum exceeds the ceiling.
        hmax = max((h for h in range(1, a)
                    if (1 << (a-h))+(1 << h)-2+width*((1 << (h-1))+1) <= ceiling),
                   default=0)
        yield from range(start, stop, 1 << (a-hmax))


@lru_cache(maxsize=128)
def breaks(n, width, e):
    """Include the odd-table transitions under u = floor((bound-1)/2)."""
    bounds = {0, 2, *read_breaks(2*n, width)}
    bounds.update(2*u+1 for u in read_breaks(n-1, width))
    edges, charges = [], []
    for bound in sorted(bounds):
        charge = (0 if bound < 2 else
                  2*bound.bit_length()+1+tables._lookup(bound, width, e)[0].ands)
        if not charges or charge != charges[-1]:
            edges.append(bound)
            charges.append(charge)
    return np.array(edges, dtype=np.int64), np.array(charges, dtype=np.int64)


def pair_cost(bounds, edges, charges):
    return charges[np.searchsorted(edges, bounds, side="right")-1]


def alignment(n, k, d, b, star):
    e = (4*d+4).bit_length()
    layout = SimpleNamespace(k=k, d=d, nodes=2*k-int(star), star=star, mass=b+e)
    return _alignment(layout, n, not star)[0].ccx


@lru_cache(maxsize=64)
def star_cost(n, k, d, b):
    """Return native StarLogs and previous clock-selection charges.

    gap_bound is symmetric in the two distances from the ends. Sum the
    half triangle left <= right and count the diagonal only once.
    """
    size = 2*k-1
    e = (4*d+4).bit_length()
    w = b+(size-1).bit_length()+3+e
    edges, charges = breaks(n, w, e)
    limits = np.array([_limit(n, i) for i in range(size)], dtype=np.int64)
    ranks = (np.arange(size, dtype=np.int64)+1)//2
    base = (3*ranks*ranks-ranks)//2
    total = 0
    for i in range(k-1):
        # For fixed i, the opposite-sign bound decreases to at most
        # limits[i]. From there the remaining pairs have constant bound.
        q = (i+1)//2
        stop = size-1-i
        if q:
            lo, hi = i, stop
            while lo < hi:
                mid = (lo+hi)//2
                if (n-int(base[i])-int(base[mid]))//q+int(ranks[mid]) <= int(limits[i]):
                    hi = mid
                else:
                    lo = mid+1
            end = lo
        else:
            end = stop
        block = slice(i, end)
        bound = limits[i]+limits[block]
        if q:
            opposite = (n-base[i]-base[block])//q+ranks[block]
            bound = np.minimum(bound, np.maximum(limits[i], opposite))
        costs = pair_cost(bound, edges, charges)
        subtotal = int(costs.sum())+2*w*int(np.count_nonzero(costs))
        tail = int(pair_cost(limits[i], edges, charges))
        tail += 2*w if tail else 0
        subtotal += (stop-end)*tail
        diagonal = tail
        if end > i:
            diagonal = int(costs[0])+2*w*int(costs[0] != 0)
        total += 2*subtotal-diagonal
    align = alignment(n, k, d, b, True)
    return total+align, total+2*align


@lru_cache(maxsize=64)
def signed_diagonals(n, k, d, b, exponent):
    """Reuse the diagonal sums for all square caps sharing a log width."""
    e = (4*d+4).bit_length()
    w = b+tables.GUARD+exponent+3+e
    edges, charges = breaks(n, w, e)
    cap = min(k, 1 << (exponent-1))
    limits = np.array([_limit(n, 2*i) for i in range(cap)], dtype=np.int64)
    base = np.zeros(cap, dtype=np.int64)
    adds = np.zeros(cap, dtype=np.int64)
    # The two positions 2i and 2i+1 have the same limit. On diagonal
    # i+j=t the admissible parity combinations have 1, 2, 1 endpoints.
    # Only the first one survives on the last diagonal of a square.
    for i, left in enumerate(limits):
        values = pair_cost(left+limits[:cap-i], edges, charges)
        base[i:] += values
        adds[i:] += w*(values != 0)
    prefix = [0]
    for price, add in zip(base, adds, strict=True):
        prefix.append(prefix[-1]+3*int(price)+4*int(add))
    return [prefix[i]+int(base[i])+int(adds[i]) for i in range(cap)]


def signed_cost(n, cap, k, d, b):
    if cap == 1:
        return 0
    exponent = (2*cap-1).bit_length()
    pairs = signed_diagonals(n, k, d, b, exponent)[cap-1]
    return (pairs+2*alignment(n, cap, d, b+tables.GUARD, False)
            +tables._sampler(cap, d, b).toffoli)


def signed_grid(g, c):
    """Same public buckets and incremental alternative as tables.signed_grid."""
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    last = prefix = total = 0
    for h, count in tables.pt.run_histogram(g.width):
        while last < h:
            cap = tables.pt._bucket(last+1, k)
            end = min(h, cap) if cap < k else h
            prefix += signed_cost(g.n, cap, k, d, b)*(end-last)
            last = end
        rolling = tables.incremental(g.n, min(h, k), d, b, h).toffoli
        total += 4*g.chunks*count*min(prefix, rolling)
    return total
