"""Dense check of virtual H-prefix cancellation at a true open rectangle.

We expose both hit tables separately. At the input exchange the two active
H paths have variable degrees, and the row signs use the actual pending hits.
The final physical exchange acts on the full degrees and no masks survive.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

if __package__:
    from .fused_frontier import _initial
    from .open_window import evolve
    from .pieri_stream import strip
    from .skew_uniform import _signed_pair
else:
    from fused_frontier import _initial
    from open_window import evolve
    from pieri_stream import strip
    from skew_uniform import _signed_pair


@lru_cache(maxsize=256)
def _grid(v, h, southwest, northeast, order=1, dual=False):
    if dual:
        src, dst, transform = _grid(h, v, northeast, southwest, order)
        def flip(label):
            path, mask = label
            transposed = sum(((mask >> (j*len(v)+i)) & 1) << (i*len(h)+j)
                             for i in range(len(v)) for j in range(len(h)))
            return path[::-1], transposed
        return tuple(map(flip, src)), tuple(map(flip, dst)), transform
    start = tuple(sorted(_initial(v, h, southwest, northeast, True)))
    if not start:
        raise ValueError("empty open sector")
    end, unitary = evolve(start, v, len(h), order)
    assert len(start) == len(end)
    return start, end, unitary


def _hits(mask, cols, rows):
    return tuple(((mask >> (i*cols)) & ((1 << cols)-1)).bit_count()
                 for i in range(rows))


def _reduce(lengths, hits):
    result = tuple(n-z for n, z in zip(lengths, hits, strict=True))
    assert min(result, default=0) >= 0
    return result


@lru_cache(maxsize=2048)
def _swap_runs(path, first, second, sign):
    """Stable block exchange, built only from ordinary adjacent Young entries."""
    assert len(path) == first+second+1
    states = {path: 1.}
    for j in range(second):
        for i in range(first+j-1, j-1, -1):
            updated = defaultdict(float)
            for source, u in states.items():
                lo, mid, hi = source[i:i+3]
                left = sum(mid)-sum(lo)
                for out, value in _signed_pair(lo, hi, left, sign)[mid].items():
                    updated[source[:i+1]+(out,)+source[i+2:]] += u*value
            states = updated
    return tuple(states.items())


@dataclass
class Check:
    target: np.ndarray
    projected: np.ndarray
    leakage: np.ndarray
    cut_dimension: int
    shared_row_phase: bool
    active_degrees: set
    middle_totals: set

    @property
    def error(self):
        return np.linalg.norm(
            np.vstack((self.projected-self.target, self.leakage)), ord=2)


def check(v, b, r, s, seed, *, omit_sign=False, order=1, dual=False):
    """Direct G_B vs inverse A, input exchange, forward B, forward A, output exchange.

    seed = (lambda, ..., R) is the entire chosen virtual H chain. Output rows
    outside this seed are kept and compared with zero. No gate approximation
    or truncation is made. When dual is true v denotes H rows, b is V,
    and the same geometry uses the transposed grid and positive row phase.
    """
    p, nb, na = len(v), len(b), len(seed)-1
    char = -1 if dual else 1
    assert seed[-1] == r and na > 0
    assert all(strip(u, w, char) for u, w in zip(seed, seed[1:]))
    a = tuple(sum(w)-sum(u) for u, w in zip(seed, seed[1:]))
    lam = seed[0]
    start, end, target = _grid(v, b, r, s, 0, dual)
    size = len(start)

    def new_layer():
        return defaultdict(lambda: np.zeros(size))

    # The A sweep starts from its OUTPUT. The still-pending B bits are
    # spectators and fix the temporary vertical margins throughout the sweep.
    expanded = new_layer()
    for col, (path, mask_b) in enumerate(start):
        v0 = _reduce(v, _hits(mask_b, nb, p))
        before, after, ua = _grid(v0, a, lam, path[p], order, dual)
        selected = after.index((seed+path[1:p+1], 0))
        for (incoming, mask_a), value in zip(before, ua[selected], strict=True):
            if value:
                expanded[incoming+path[p+1:], mask_a, mask_b][col] += value

    # At the cut, interchange only active paths and count row-wise inversions.
    swapped = new_layer()
    shared = False
    active_degrees = set()
    for (path, mask_a, mask_b), vector in expanded.items():
        ca, cb = _hits(mask_a, na, p), _hits(mask_b, nb, p)
        exponent = sum(x*y for x, y in zip(ca, cb, strict=True))
        shared |= bool(exponent % 2)
        sign = 1 if omit_sign else (-char)**exponent
        active_degrees.add((sum(a)-sum(ca), sum(b)-sum(cb)))
        for moved, value in _swap_runs(path[p:], na, nb, char):
            swapped[path[:p]+moved, mask_b, mask_a] += sign*value*vector

    # Process B with only the A row deficits, retaining the old active A path.
    middle = new_layer()
    for (path, mask_b, mask_a), vector in swapped.items():
        v0 = _reduce(v, _hits(mask_a, na, p))
        local = path[:p+nb+1]
        before, after, ub = _grid(v0, b, lam, local[-1], order, dual)
        selected = before.index((local, mask_b))
        for (out, _), value in zip(after, ub[:, selected], strict=True):
            if value:
                middle[out+path[p+nb+1:], mask_a] += value*vector

    # A is last. Its full vertical margins apply, and B has become the bottom path.
    final = new_layer()
    totals = set()
    for (path, mask_a), vector in middle.items():
        totals.add(path[nb])
        before, after, ua = _grid(v, a, path[nb], s, order, dual)
        selected = before.index((path[nb:], mask_a))
        for (out, _), value in zip(after, ua[:, selected], strict=True):
            if value:
                final[path[:nb]+out] += value*vector

    # Move B,A back to A,B on the bottom edge. No auxiliary flags are used.
    restored = new_layer()
    for path, vector in final.items():
        for moved, value in _swap_runs(path[:nb+na+1], nb, na, char):
            restored[moved+path[nb+na+1:]] += value*vector
    projected = np.vstack([restored.pop(seed+path[1:], np.zeros(size)) for path, _ in end])
    leakage = np.asarray(list(restored.values())).reshape((-1, size))
    return Check(target, projected, leakage, len(expanded), shared, active_degrees, totals)


def relative_prefix(heights, k, d):
    """Rounded column heights, plateau scale P and virtual-strip cap L."""
    if not k <= d <= k*k or sum(heights) > k*k:
        raise ValueError("invalid public caps")
    p = 1
    while p**6 * d**5 < k**10:
        p *= 2
    lo, hi = 0, k
    while lo + 1 < hi:
        mid = (lo+hi)//2
        if mid**4 * k**2 < d**3:
            lo = mid
        else:
            hi = mid

    def truncate(v):
        if not v or v >= p*hi:
            return v
        step = max(1, (1 << (v.bit_length()-1))//p)
        return v//step*step

    return tuple(map(truncate, heights)), p, hi
