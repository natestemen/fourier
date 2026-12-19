"""Estimate a finite grid with a sparse frontier and packed particle calls.

Uses the channel budget from shared_table_cost and prices normalized
probability rotations on both sides.
See docs/qft/compiler/packed-table-cost.md for the reversible controller.
"""

import argparse
import csv
import sys
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from .adjacent_boxes import plan
from .adjacent_launch_cost import launch_cell_cost
from .compact_log_masses import compact_plan
from .direct_clifford_cost import (
    DEFAULT_EPSILON, direct_core, direct_cost, gradient_cost, kickback_cost,
)
from .extraction_cost import extraction_cost
from .fast_log_masses import fast_plan
from .normalized_angles import best_rotation
from .normalized_masses import Layout
from .open_cell_cost import open_cell_cost
from .packed_pulses import limits
from .shared_table_cost import boundary_cost, run_histogram, schedule
from .slab_crossover import compare, direct_angles
from .stream_frontier import dynamic_cost
from .stream_masses import plan as row_plan


@dataclass(frozen=True)
class Estimate:
    n: int
    chunks: int
    block: int
    rewind: int
    cells: int
    ticks: int
    angle_bits: int
    table_type: str
    shape_bits: int
    hit_bits: int
    frontier_scratch: int
    mass_bits: int
    children: int
    actions: int
    transfers: int
    boundary: int
    signed_tables: int
    signed_tree: int
    tables: int
    walk_rotations: int
    walk_logic: int
    geometry: int
    routing: int
    controller: int
    gradient: int

    @property
    def total(self):
        return (self.children + self.actions + self.transfers + self.boundary +
                self.signed_tables + self.signed_tree + self.tables +
                self.walk_rotations + self.walk_logic + self.geometry +
                self.routing + self.controller + self.gradient)


def _price(gates, relative):
    return gates.relative_total if relative else gates.total


@lru_cache(maxsize=8192)
def _table(n, k, d, b, relative, policy, signed=False):
    if policy not in ("fast", "compact", "stream"):
        raise ValueError("unknown table policy")
    stream = policy != "fast"
    layout = Layout(k, d, b, star=not signed)
    small = row_plan(layout, area=n, stream=stream, left_only=signed)
    selected = _price(small.gates, relative), small.peak, "streamed" if stream else "retained"
    if policy != "stream":
        builder = fast_plan if policy == "fast" else compact_plan
        fast = builder(n, k, d, b, star=not signed, relative=relative)
        name = "convolution" if policy == "fast" else "compact"
        selected = min(selected, (_price(fast.table, relative), fast.space, name))
    return selected


def _bucket(v, k):
    """A small family of public square table capacities, rounded up."""
    unit = 1 << max(0, v.bit_length()-4)
    return min(k, ((v+unit-1)//unit)*unit)


def signed_cost(g, c, relative, policy):
    """Price all signed deletions on both boundaries of the two regions."""
    n, m = g.n, g.chunks
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    # Cap the number of occupied intervals by the remaining public length.
    signed_tables = signed_tree = signed_peak = 0
    computed = best_rotation(2*b+6, b, relative=relative).total
    width = b+4*d+k.bit_length()+1
    branch = computed+500*width*(1+width.bit_length())
    # Sum all deletions by ranges of constant bucket width.
    hist = run_histogram(g.width)
    prefix, trees, last = 0, 0, 0
    for h, count in hist:
        while last < h:
            capacity = _bucket(last+1, k)
            end = min(h, capacity) if capacity < k else h
            price, peak, _ = _table(n, capacity, d, b, relative, policy, True)
            prefix += (end-last)*price
            trees += (end-last)*((1 << (capacity-1).bit_length())-1)
            signed_peak = max(signed_peak, peak)
            last = end
        signed_tables += 4*m*count*prefix
        signed_tree += 4*m*count*trees*branch
    return signed_tables, signed_tree, signed_peak


@lru_cache(maxsize=16384)
def _setup(n, m, cells, eps, relative, policy):
    g = compare(n, m)
    s = n.bit_length()+2
    # Cell error is assigned per actual crossing, even when it spans ticks.
    c = schedule(replace(g, cells=cells), eps)
    k, d, b, p = c.mode_cap, c.bits, c.angle_bits, c.child_bits
    children = sum(direct_core(v, p, c.weight_bits, s=s, mass=c.child_mass_bits,
                               relative=relative, normalize=True, one_line=False).total
                   for v in (g.width, g.width)+g.band_caps)*4*m
    generator = best_rotation(2*s, b, unit_numerator=True, relative=relative).total
    actions = c.generators*(generator + 200*s*s + 5000*s)
    transfers = (extraction_cost(n, m).total +
                 c.uniform*(kickback_cost(b).total + 500*s + 4*(b+1)))
    signed_tables, signed_tree, signed_peak = signed_cost(g, c, relative, policy)
    # Two run interfaces, original exact strip budgets, packed matching maps.
    boundary = boundary_cost(replace(g, cells=cells), c)
    table, peak, kind = _table(n, k, d, b, relative, policy)
    geometry = open_cell_cost(k, d, k, b)
    base = (children, actions, transfers, boundary, signed_tables, signed_tree)
    return (c, base, table, max(peak, signed_peak), kind,
            geometry.total + 2*geometry.geometry + 2000*s*k,
            gradient_cost(max(b, p), eps).total)


@lru_cache(maxsize=32768)
def _walk(k, d, b, q, relative):
    w = plan(k, d)
    computed = best_rotation(2*b+6, b, relative=relative).total
    angles = q*(w.per_particle*(computed+4*(2*b+6)) +
                w.public_per_particle*kickback_cost(b).total)
    return angles, launch_cell_cost(k, d, q, b).total


def estimate(n, m, q, moves, epsilon=DEFAULT_EPSILON, *, relative=False, policy="fast"):
    sides = [limits(n, m, q, moves, second) for second in (False, True)]
    cells = sum(x.cells for x in sides)
    ticks = sum(x.pulses for x in sides)
    hits = max(x.cells for x in sides)
    cfg, base, table, peak, kind, geo, grad = _setup(n, m, cells, Fraction(epsilon),
                                                    relative, policy)
    k, d, b = cfg.mode_cap, cfg.bits, cfg.angle_bits
    if q > k:
        raise ValueError("pulse block exceeds the number of modes")
    rot, logic = _walk(k, d, b, q, relative)
    f = dynamic_cost(n)
    # A separate edge gather on entry and exit, and moves before/after the loop.
    routing = (ticks*(2*f.cell+(moves+1)*f.move) + 8*n*f.move +
               2*cfg.runs*f.boundary + 4*(d+1))
    s = n.bit_length()+2
    controller = (ticks*((3000+200*moves)*s*n + 200*hits + 10000*s*s)
                  + 20000*s*n*n)
    return Estimate(n, m, q, moves, cells, ticks, b, kind, f.persistent_bits, hits,
                    f.scratch_bits, peak, *base, ticks*table, ticks*rot, ticks*logic,
                    ticks*geo, routing, controller, grad)


def choices(n, m):
    w = (n+m-1)//m
    k = 1+(isqrt(1+8*n)-1)//2
    root = isqrt(w)
    # Include both sides of frequent dyadic lookup and merge padding jumps.
    candidates = {(root*t+19)//40 for t in range(3, 25)}
    for j in range(root.bit_length()+1):
        candidates.update((1 << j, (1 << j)//3, (1 << j)//2-1))
    return sorted(x for x in candidates if max(1, root//18) <= x <= min(k, root))


def _layouts(n, max_chunks):
    if min(n, max_chunks) < 2:
        raise ValueError("need at least two chunks")
    for m in range(2, min(n, max_chunks)+1):
        for q in choices(n, m):
            for moves in (4, 8, 16):
                yield m, q, moves


@lru_cache(maxsize=512)
def rotation_floor(n, epsilon=DEFAULT_EPSILON, *, relative=False, max_chunks=64):
    """Minimize literal generator and particle rotations over all sampled layouts.

    Independent of the mass policy. Ignore all arithmetic outside the
    rotations, including the entire mass builder and the control network.
    """
    shortest = {}
    for m, q, moves in _layouts(n, max_chunks):
        sides = [limits(n, m, q, moves, side) for side in (False, True)]
        slots = q*sum(x.pulses for x in sides)
        key = m, sum(x.cells for x in sides)
        shortest[key] = min(shortest.get(key, slots), slots)
    prices = []
    for (m, cells), slots in shortest.items():
        g = compare(n, m)
        c = schedule(replace(g, cells=cells), epsilon)
        b = c.angle_bits
        width = 2*(n.bit_length()+2)
        child = best_rotation(width, c.child_bits, unit_numerator=True, relative=relative)
        action = best_rotation(width, b, unit_numerator=True, relative=relative)
        count = 4*m*sum(direct_angles(v)[0] for v in (g.width, g.width)+g.band_caps)
        walk = plan(c.mode_cap, c.bits)
        computed = best_rotation(2*b+6, b, relative=relative)
        prices.append(count*child.total + c.generators*action.total
                      + slots*walk.per_particle*computed.total)
    return min(prices)


def sweep(n, epsilon=DEFAULT_EPSILON, *, relative=False, policy="fast", max_chunks=64):
    best = min((estimate(n, m, q, moves, epsilon, relative=relative, policy=policy)
                for m, q, moves in _layouts(n, max_chunks)),
               key=lambda x: x.total)
    return direct_cost(n, epsilon, relative=relative, normalize=True), best


def write_sweep(ns, out, epsilon=DEFAULT_EPSILON):
    """Emit all six compiler settings in a reproducible order."""
    writer = None
    for n in ns:
        for relative in (False, True):
            for policy in ("fast", "compact", "stream"):
                direct, best = sweep(n, epsilon, relative=relative, policy=policy)
                floor = direct.generator_rotation_gates
                row = dict(epsilon=str(epsilon), relative=int(relative), policy=policy,
                           **asdict(best), grid_upper=best.total, direct_rotation_floor=floor,
                           direct_upper=direct.total,
                           min_grid_rotation_floor=rotation_floor(n, epsilon, relative=relative),
                           upper_over_direct_floor=best.total/floor)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="+", type=int)
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--policy", choices=("fast", "compact", "stream"), default="fast")
    parser.add_argument("--csv", action="store_true", help="sweep both compilers and all policies")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--epsilon", type=Fraction, default=DEFAULT_EPSILON)
    args = parser.parse_args()
    if args.csv:
        write_sweep(args.n, sys.stdout, args.epsilon)
    else:
        for n in args.n:
            direct, best = sweep(n, args.epsilon, relative=args.relative, policy=args.policy)
            floor = direct.generator_rotation_gates
            lower = rotation_floor(n, args.epsilon, relative=args.relative)
            print(n, best.chunks, best.block, best.rewind, best.total, floor,
                  best.total/floor, lower/direct.total, flush=True)
            if args.details:
                print(asdict(best), flush=True)
