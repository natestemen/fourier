"""Finite angle budgets including signed paths and table setup sensitivity.

One packed grid region can use static row/column capacities for a finite
implementation. Count padded probability-angle slots, keeping reversible
arithmetic in *separate* units. No synthesis or hardware prices are assumed.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt

if __package__:
    from .balanced_box_launch import Plan, plan
    from .slab_crossover import Comparison, compare, digit_angles
else:
    from balanced_box_launch import Plan, plan
    from slab_crossover import Comparison, compare, digit_angles


@lru_cache(maxsize=1024)
def boundary_slots(w, modes):
    """One chunk, one axis, summed over both orientations.

    V column j in the band starting at row r has length bound
    min(r, floor(w/j)-r+1). Aggregate constant floor quotients.
    """
    conversion = placement = 0

    def add(h, multiplicity):
        nonlocal conversion, placement
        leaves = 1 << (min(h, modes)-1).bit_length()
        # Both ends of each region pay the full one-box loop, even
        # for an incoming strip with no old symbols.
        conversion += 2*multiplicity*h*(leaves-1)
        # One unprepare of the old-slot placement per incoming run.
        placement += multiplicity*digit_angles(h)

    for j in range(w.bit_length()):
        r = 1 << j
        for start, end, horizontal in ((r, min(2*r-1, w), True), (1, w//r, False)):
            while start <= end:
                quotient = w//start
                last = min(end, w//quotient)
                add(quotient if horizontal else min(r, quotient-r+1), last-start+1)
                start = last+1
    return conversion, placement


@dataclass(frozen=True)
class Budget:
    grid: Comparison
    cfg: Plan
    signed: int
    placement: int
    wedge: int

    @property
    def rotations(self):
        return (self.grid.transfers + self.grid.particles*self.cfg.per_particle
                + self.signed + self.placement + self.wedge)

    @property
    def original_rotations(self):
        return self.grid.box_total + self.signed + self.placement + self.wedge

    @property
    def contributions(self):
        # One slot for each mode/offset on each side of each witness step.
        # Price includes reversal. Excludes final descriptor preparation,
        # mass computation and lookups.
        return self.grid.cells*2*self.cfg.capacity*(4*self.cfg.bits-1)*(self.cfg.terms-1)

    @property
    def headroom(self):
        return Fraction(self.grid.direct-self.rotations, self.contributions)


def budget(n, chunks):
    g = compare(n, chunks)
    k = 1+(isqrt(1+8*n)-1)//2
    cfg = plan(k, (2*n).bit_length())
    signed, placement = boundary_slots(g.width, k)
    # Give each allocated particle ceil(log2(K+1)) splits at either wedge.
    return Budget(g, cfg, 2*chunks*signed, 2*chunks*placement,
                  2*g.particles*k.bit_length())


def sweep(n, max_chunks=64, price=Fraction(0)):
    """Price of a witness contribution and its reversal in angle equivalents."""
    if price < 0 or max_chunks < 2 or n < 2:
        raise ValueError("invalid price or sweep range")
    return min((budget(n, m) for m in range(2, min(n, max_chunks)+1)),
               key=lambda a: a.rotations + price*a.contributions)


def original_sweep(n, max_chunks=64):
    """Minimize the old walk with the same boundary and wedge charges."""
    if min(n, max_chunks) < 2:
        raise ValueError("invalid sweep range")
    return min((budget(n, m) for m in range(2, min(n, max_chunks)+1)),
               key=lambda a: a.original_rotations)


if __name__ == '__main__':
    print("Ratios vs direct data-dependent angles. Last columns reoptimize M")
    print("at illustrative prices per padded witness contribution. No gate calibration.")
    print("n   old M   old/direct   M   balanced/direct   spare angles/contribution   price=.01   price=.1")
    for n in (10**3, 10**4, 10**5, 200000, 250000, 500000, 10**6, 3*10**6):
        a = sweep(n)
        scores = []
        for price in (Fraction(1, 100), Fraction(1, 10)):
            paid = sweep(n, price=price)
            scores.append(float((paid.rotations+price*paid.contributions)/paid.grid.direct))
        old = original_sweep(n)
        print(n, old.grid.chunks, f"{old.original_rotations/old.grid.direct:.4f}",
              a.grid.chunks, f"{a.rotations/a.grid.direct:.4f}",
              f"{float(a.headroom):.5f}", *(f"{v:.4f}" for v in scores))
