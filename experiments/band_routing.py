"""Public row capacities and oriented stages from docs/qft/routing/band-routing.md.

The schedule uses band identities, including empty slots. A pair (a,b)
in a stage means that a immediately precedes b and crosses it stably.
This traces the permutation, not the amplitudes of the mixed exchanges.
"""

from functools import lru_cache
from typing import NamedTuple


class Capacity(NamedTuple):
    first: int  # inclusive zero-based row index
    stop: int   # exclusive row index, also the horizontal slot bound
    width: int  # vertical slot bound


@lru_cache(maxsize=128)
def capacities(w, ell):
    """Use integer powers throughout, including at perfect powers."""
    if w < 1 or ell < 1:
        raise ValueError("positive chunk width and band count required")

    def root(n):
        lo, hi = 0, w+1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if mid**ell <= n:
                lo = mid
            else:
                hi = mid
        return lo

    cuts = [0] + [root(w**i) for i in range(1, ell+1)]
    return tuple(Capacity(cuts[j], cuts[j+1], cuts[ell-j]) for j in range(ell))


class Band(NamedTuple):
    panel: int
    chunk: int
    index: int


class Stage(NamedTuple):
    horizontal: tuple[Band, ...]
    vertical: tuple[Band, ...]
    swaps: tuple[tuple[Band, Band], ...]

    def adjoint(self):
        return Stage(self.horizontal, self.vertical,
                     tuple((b, a) for a, b in reversed(self.swaps)))


def panel_stages(left, right, ell):
    """Collect each index, cross the groups and reverse both collections."""
    if min(left, right, ell) < 1:
        raise ValueError("positive panel sizes and band count required")
    gather = []
    for side, count in enumerate((left, right)):
        for j in range(ell-1):
            h = tuple(Band(side, i, j) for i in range(count))
            v = tuple(Band(side, i, k) for i in range(count) for k in range(j+1, ell))
            # Earlier selected bands have already moved to the front.
            swaps = tuple((a, b) for b in h for a in reversed(v) if a.chunk < b.chunk)
            if swaps:
                gather.append(Stage(h, v, swaps))
    yield from gather
    for k in range(ell):
        b = tuple(Band(1, i, k) for i in range(right))
        for j in reversed(range(ell)):
            a = tuple(Band(0, i, j) for i in range(left))
            h, v = (a, b) if j <= k else (b, a)
            yield Stage(h, v, tuple((x, y) for y in b for x in reversed(a)))
    for stage in reversed(gather):
        yield stage.adjoint()
