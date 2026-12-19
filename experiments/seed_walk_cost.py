"""Finite Clifford+T estimate using projected children and log-coin walks.

The direct competitor is unchanged from packed_table_cost. See
docs/qft/compiler/seed-walk-cost.md for the controller and scope.
"""
import argparse
import csv
import sys
from dataclasses import dataclass, asdict, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt

from . import gap_logs, uniform_particle
from .direct_clifford_cost import DEFAULT_EPSILON, direct_cost, gradient_cost, kickback_cost
from .direct_qft_precision_schedule import ceil_log2
from .extraction_cost import extraction_cost
from .local_particle import error_coefficient, price as local_price
from .axial_lookup import generator, reprice
from .open_cell_cost import open_cell_cost
from .packed_children import child_cost
from .packed_pulses import limits
from .packed_table_cost import signed_cost
from .shared_table_cost import schedule
from .slab_crossover import compare
from .stream_frontier import _window, dynamic_cost


@dataclass(frozen=True)
class Cost:
    n: int
    chunks: int
    block: int
    moves: int
    cells: int
    ticks: int
    angle_bits: int
    child_bits: int
    mass_bits: int
    walk: str
    ordinary: int
    known: int
    actions: int
    transfers: int
    boundary: int
    signed_tables: int
    signed_tree: int
    tables: int
    particles: int
    geometry: int
    routing: int
    controller: int
    gradient: int

    @property
    def total(self):
        return (self.ordinary+self.known+self.actions+self.transfers+self.boundary
                + self.signed_tables+self.signed_tree+self.tables+self.particles
                + self.geometry+self.routing+self.controller+self.gradient)


def boundary_cost(g, c):
    """Keep global maps on live positions and charge sparse/dense adapters."""
    n, s, k = g.n, g.n.bit_length()+2, c.mode_cap
    records = 1 << (8*n-1).bit_length()
    ell = records.bit_length()-1
    comparisons = records*ell*(ell+1)//4
    joins = 512*(1600*s*comparisons + 4000*s*records)
    adapters = 1000*s*n*(c.steps+g.cells)
    # Merge already sorted toggles. Request at most two endpoints per box.
    strips = (100000*s*(c.steps*k+c.run_squares+c.steps//2*k)
              + 10000*s*c.runs*k*(1+k.bit_length()))
    return joins+adapters+strips


def precision(g, eps):
    """Retain child schedule, recalculate b for either particle circuit."""
    c = schedule(g, eps)
    k, d = c.mode_cap, c.bits
    xi = eps/(8*g.cells)
    walk = uniform_particle.precision(k, d, xi)
    local = ceil_log2(2*error_coefficient(k)/xi)
    other = 4*c.steps+3*(c.branches+c.uniform+c.generators)
    b = max(16, walk.angle_bits, local, ceil_log2(8*other/eps))
    return replace(c, angle_bits=b)


@lru_cache(maxsize=8192)
def _fixed(n, m, cells, eps, relative, tables):
    g = replace(compare(n, m), cells=cells)
    c = precision(g, eps)
    k, d, b, s = c.mode_cap, c.bits, c.angle_bits, n.bit_length()+2
    children = child_cost(n, m, c, relative=relative, tables=tables)
    gen = generator(n, s, b, relative, tables)
    actions = c.generators*gen.total
    transfers = (extraction_cost(n, m).total +
                 c.uniform*(kickback_cost(b).total + 500*s + 4*(b+1)))
    signed, tree, peak = signed_cost(g, c, relative, "fast")
    fixed = (children.ordinary, children.known, actions, transfers,
             boundary_cost(g, c), signed, tree)
    table = gap_logs.plan(n, k, d, b, relative=relative)
    log_price = table.gates.relative_total if relative else table.total
    geometry = open_cell_cost(k, d, k, b)
    conversion = geometry.total+2*geometry.geometry+2000*s*k
    gradient = gradient_cost(max(b, c.child_bits), eps).total
    f = dynamic_cost(n)
    gather = _window(n, k, d)[0]
    start = 8*n*f.move+2*c.runs*f.boundary+4*(d+1)
    turn = f.cell+2*gather
    move = f.move-_window(2*n, k, d)[0]+gather
    return (c, fixed, max(peak, table.space), log_price, conversion, gradient,
            start, turn, move)


def estimate(n, m, q, moves, epsilon=DEFAULT_EPSILON, *, relative=False, walk="best", tables=False):
    if moves > 16 or walk not in ("best", "uniform", "local"):
        raise ValueError("unsupported clock or particle template")
    sides = [limits(n, m, q, moves, second) for second in (False, True)]
    cells = sum(x.cells for x in sides)
    ticks = sum(x.pulses for x in sides)
    hits = max(x.cells for x in sides)
    c, fixed, peak, log, geo, grad, start, turn, move = _fixed(
        n, m, cells, Fraction(epsilon), relative, tables)
    k, d, b, s = c.mode_cap, c.bits, c.angle_bits, n.bit_length()+2
    options = []
    if walk in ("uniform", "best"):
        options.append((uniform_particle.cost(k, d, q, b, relative=relative).total, "uniform"))
    if walk in ("local", "best"):
        options.append((local_price(k, d, b, q, relative=relative).total, "local"))
    particle, method = min(options)
    routing = start+ticks*(turn+(moves+1)*move)
    controller = ticks*((1700+120*moves)*s*n+70*hits+10000*s*s)+20000*s*n*n
    return Cost(n, m, q, moves, cells, ticks, b, c.child_bits, peak, method, *fixed,
                ticks*log, ticks*particle, ticks*geo, routing, controller, grad)


def choices(n, m):
    w = (n+m-1)//m
    k = 1+(isqrt(1+8*n)-1)//2
    return range(1, min(k, 40, 2*isqrt(w))+1)


def sweep(n, epsilon=DEFAULT_EPSILON, *, relative=False, max_chunks=32, walk="best", tables=False):
    if min(n, max_chunks) < 2:
        raise ValueError("need at least two chunks")
    best = min((estimate(n, m, q, moves, epsilon, relative=relative, walk=walk, tables=tables)
                for m in range(2, min(n, max_chunks)+1) for q in choices(n, m)
                for moves in (2, 4, 6, 8, 12, 16)), key=lambda item: item.total)
    direct = direct_cost(n, epsilon, relative=relative, normalize=True)
    return reprice(direct, n.bit_length()+2, relative, tables), best


def write_sweep(ns, out, epsilon=DEFAULT_EPSILON):
    writer = None
    for n in ns:
        for relative in (False, True):
            for tables in (False, True):
                direct, best = sweep(n, epsilon, relative=relative, tables=tables)
                lower = direct.generator_rotation_gates
                row = dict(epsilon=str(epsilon), relative=int(relative), tables_enabled=int(tables),
                           **asdict(best),
                           grid_upper=best.total, direct_rotation_floor=lower,
                           direct_upper=direct.total, upper_over_direct_floor=best.total/lower)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="+", type=int)
    parser.add_argument("--csv", action="store_true", help="both Toffoli conventions")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--walk", choices=("best", "local", "uniform"), default="best")
    parser.add_argument("--tables", action="store_true", help="also allow axial lookups on both sides")
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--epsilon", type=Fraction, default=DEFAULT_EPSILON)
    args = parser.parse_args()
    if args.csv:
        write_sweep(args.n, sys.stdout, args.epsilon)
    else:
        for n in args.n:
            direct, best = sweep(n, args.epsilon, relative=args.relative, walk=args.walk, tables=args.tables)
            lower = direct.generator_rotation_gates
            print(n, best.chunks, best.block, best.moves, best.total, lower,
                  best.total/lower, flush=True)
            if args.details:
                print(asdict(best), flush=True)
