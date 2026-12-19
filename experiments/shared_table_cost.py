"""Finite-size Clifford+T comparison for direct induction and one grid.

Count actual reversible templates where available and use explicit constructive
ceilings elsewhere. See docs/qft/compiler/shared-table-cost.md for the scope.
Run from the checkout with python -m experiments.shared_table_cost 1000 10000.
"""
import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from .adjacent_boxes import plan, precision
from .adjacent_launch_cost import launch_grid_cost
from .direct_clifford_cost import (
    DEFAULT_EPSILON, direct_core, direct_cost, gradient_cost, kickback_cost, rotation_cost,
)
from .direct_qft_precision_schedule import ceil_log2, column_precision_schedule
from .extraction_cost import extraction_cost
from .normalized_masses import Layout, table_cost
from .open_cell_cost import open_grid_cost
from .slab_crossover import compare, digit_angles


@lru_cache(maxsize=1024)
def run_histogram(w):
    """Single chunk. Collect both H and V capacities by equal floor quotients."""
    counts = {}
    for j in range(w.bit_length()):
        r = 1 << j
        for lo, hi, horizontal in [(r, min(w, 2*r-1), True), (1, w//r, False)]:
            while lo <= hi:
                q = w//lo
                last = min(hi, w//q)
                h = q if horizontal else min(r, q-r+1)
                counts[h] = counts.get(h, 0)+last-lo+1
                lo = last+1
    return tuple(sorted(counts.items()))


def _round_up(value, base):
    return base*((value+base-1)//base)


@dataclass(frozen=True)
class Schedule:
    angle_bits: int
    child_bits: int
    weight_bits: int
    child_mass_bits: int
    child_steps: int
    steps: int
    branches: int
    uniform: int
    generators: int
    runs: int
    run_squares: int
    mode_cap: int
    bits: int


def schedule(grid, epsilon=DEFAULT_EPSILON):
    eps = Fraction(epsilon)
    if not 0 < eps <= Fraction(1, 2):
        raise ValueError("channel error must lie in (0,1/2]")
    n, m, w = grid.n, grid.chunks, grid.width
    k, d = 1+(isqrt(1+8*n)-1)//2, (2*n).bit_length()
    runs = squares = steps = branches = 0
    uniform = grid.digits
    for h, count in run_histogram(w):
        slots = 2*m*count
        runs += slots
        squares += slots*h*h
        steps += 2*slots*h
        branches += 2*slots*h*((1 << (min(k, h)-1).bit_length())-1)
        uniform += slots*digit_angles(h)
    generators = grid.chunk_actions + grid.band_actions + grid.unsorts
    local = 4*steps+3*(branches+uniform+generators)
    exterior = precision(k, d, eps/(8*grid.cells))
    bits = _round_up(max(exterior.angle_bits, ceil_log2(8*local/eps)), 4)
    # One clean operator budget per direct column, including amplification.
    children = (w, w)+grid.band_caps
    size = 4*m*sum(v*(4*(isqrt(v-1)+1)+1) for v in children)
    child = column_precision_schedule(max(w, 2), eps/(8*size))
    p, b = _round_up(child.angle_bits+2, 4), _round_up(child.weight_bits, 8)
    mass = _round_up(b+child.corner_capacity.bit_length(), 16)
    return Schedule(bits, p, b, mass, size, steps, branches, uniform, generators,
                    runs, squares, k, d)


def boundary_cost(grid, cfg):
    """Global position maps, interval conversion and per-step Boolean work."""
    s = grid.n.bit_length()+2
    # A fixed sorting pass on one bank of ordinary records and tagged hits.
    records = 1 << (grid.cells+cfg.steps+4*grid.n-1).bit_length()
    depth = records.bit_length()-1
    comparisons = records*depth*(depth+1)//4
    global_maps = 512*(1600*s*comparisons+4000*s*records)
    # Both ends of every run. See the per-record scan budget in the note.
    k = cfg.mode_cap
    strips = 100000*s*(cfg.runs*k*k + cfg.steps*k + cfg.run_squares)
    return global_maps + strips


@dataclass(frozen=True)
class GridCost:
    n: int
    chunks: int
    cells: int
    particles: int
    schedule: Schedule
    children: int
    actions: int
    uniform: int
    transfers: int
    boundary: int
    signed_tables: int
    signed_tree: int
    tables: int
    walk_rotations: int
    walk_logic: int
    geometry_and_wedges: int
    gradient: int
    kernel_floor: int

    @property
    def total(self):
        return (self.children + self.actions + self.uniform + self.transfers
                + self.boundary + self.signed_tables + self.signed_tree
                + self.tables + self.walk_rotations + self.walk_logic
                + self.geometry_and_wedges + self.gradient)


@lru_cache(maxsize=32768)
def _child(v, s, p, b, mass, relative):
    return direct_core(v, p, b, s=s, mass=mass, relative=relative)


def grid_cost(n, chunks, epsilon=DEFAULT_EPSILON, *, relative=False):
    epsilon = Fraction(epsilon)
    g = compare(n, chunks)
    n, m, s = g.n, g.chunks, g.n.bit_length()+2
    cfg = schedule(g, epsilon)
    k, d, b = cfg.mode_cap, cfg.bits, cfg.angle_bits
    walk = plan(k, d)
    computed = rotation_cost(2*b+6, b, relative=relative).total
    public = kickback_cost(b).total
    p = cfg.child_bits
    children = [_child(v, s, p, cfg.weight_bits, cfg.child_mass_bits, relative)
                for v in (g.width, g.width)+g.band_caps]
    child_price = 4*m*sum(c.total for c in children)
    generator = rotation_cost(2*s, b, unit_numerator=True, relative=relative).total
    actions = cfg.generators*(generator+200*s*s+5000*s)
    uniform = cfg.uniform*(public+500*s+4*(b+1))

    def table_price(layout):
        cost = table_cost(layout)
        return cost.relative_total if relative else cost.total

    signed = sum(4*m*h*count*table_price(Layout(min(k, h), d, b, False))
                 for h, count in run_histogram(g.width))
    # Prefix differences, shortening, separate operand copies and predicate.
    width = b+4*d+k.bit_length()+1
    per_branch = computed+500*width*(1+width.bit_length())
    tables = g.cells*table_price(Layout(k, d, b))
    angles = g.particles*(walk.per_particle*(computed+4*(2*b+6))
                          + walk.public_per_particle*public)
    logic = launch_grid_cost(n, m, b).total
    gradient = gradient_cost(max(b, p), epsilon).total
    floor = (4*m*sum(c.generator_rotation_gates for c in children)
             + cfg.generators*generator + signed + cfg.branches*computed
             + tables + g.particles*walk.per_particle*computed)
    return GridCost(n, m, g.cells, g.particles, cfg, child_price, actions, uniform,
                    extraction_cost(n, m).total, boundary_cost(g, cfg), signed,
                    cfg.branches*per_branch, tables, angles, logic,
                    open_grid_cost(n, m, b).total, gradient, floor)


def sweep(n, epsilon=DEFAULT_EPSILON, max_chunks=64, *, relative=False):
    if min(n, max_chunks) < 2:
        raise ValueError("need at least two chunks")
    direct = direct_cost(n, epsilon, relative=relative)
    trials = [grid_cost(n, m, epsilon, relative=relative)
              for m in range(2, min(max_chunks, n)+1)]
    return direct, min(trials, key=lambda t: t.total), min(trials, key=lambda t: t.kernel_floor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="+", type=int)
    parser.add_argument("--epsilon", type=Fraction, default=DEFAULT_EPSILON)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--relative", action="store_true",
                        help="Use phase cancellation for both CORDICs and grid mass tables")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    print("n  m  grid_upper  direct_generator_floor  direct_upper  "
          "grid_upper/direct_floor  min_grid_floor/direct_upper")
    for n in args.n:
        direct, grid, cheapest = sweep(n, args.epsilon, args.max_chunks,
                                       relative=args.relative)
        print(n, grid.chunks, grid.total, direct.generator_rotation_gates, direct.total,
              f"{grid.total/direct.generator_rotation_gates:.5f}",
              f"{cheapest.kernel_floor/direct.total:.5f}", flush=True)
        if args.details:
            print(asdict(grid), flush=True)
