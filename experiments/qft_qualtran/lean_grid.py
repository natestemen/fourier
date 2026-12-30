"""Finite grid with a materialized frontier, plugged into hybrid.Layout.

Only replace the split root. Copy the entire descendant tree, including
adjoints and all allowances, from the previous tight one-grid comparator.
"""
from collections import Counter
from functools import cached_property, lru_cache

from attrs import frozen

from . import hybrid, lean_geometry as geo
from .boundary import PendingHit
from .hybrid import Layout, cost, grid
from .lean_boundary import strip_cost, transfer_cost
from .lean_route import Commands, Compact, MapPositions, OrderedCopy, PageRoute, levels, pad, tape_passes
from .lean_star import LeanStar, star_cost
from .lean_walk import LeanWalk, walk_cost
from .paper import ArithmeticAllowance
from .resources import Schedule, gates, retained, toffoli_class
from .tight_clock import adaptive, limits


@frozen
class Sweep:
    q: int
    cells: int
    ticks: int


def endpoints(n, vertex):
    """Price the joins between padded strip slots and occupied vertices.

    Four path boundaries. Build a path over occupied ordinary words
    (<=2n), inserting markers for the <=2n live runs, even empty strips.
    Prefix path updates can use 2n box slots and copy out at the markers.
    Gather adjacent vertex pairs by address to run order. Each join fits
    <=3n run descriptors plus <=2n occupied records. Allow eight passes
    per boundary, including original order recovery, both XOR directions
    and erasure. A marker needs at most one pair of vertices, plus keys.
    """
    s = n.bit_length()+2
    # Charge full-size switches even on marker-only and word passes.
    yield from retained(OrderedCopy(pad(6*n), 2*vertex+16*s, 8*s), 32)
    yield ArithmeticAllowance("marker scans", 32*pad(6*n)*80*s), 1


def score(n, c, sweep, per_cell, per_slot):
    """Exact variable part of a sweep, except for directory setup.

    Directory is built once per region and counted in the final graph.
    Its small q-dependent compilation cost is omitted only in *selection*.
    """
    s, t = n.bit_length()+2, sweep.ticks
    amount = t*(per_cell+4*c.mode_cap*(c.bits+1)+sweep.q*per_slot+2*max(1, sweep.cells)-1+(10000*s*s+14)//15)
    for count, size, p, controls in levels(n, t):
        b = Compact(size, p*2*c.mode_cap*(c.bits+1)).profile
        amount += count*(controls+2*(b.products+b.swaps))
    for size, count in tape_passes(n, sweep.cells, t):
        amount += count*(OrderedCopy(size, 16*s, 8*s).profile.products+80*s*size)
    return amount


def fixed(n, m, q, second):
    # A materialized vertex bank skips rewind commands entirely. B=n+1
    # is a device for asking the old clock for the useful ticks alone.
    cap = limits(n, m, q, n+1, second)
    return Sweep(q, cap.cells, cap.pulses)


@lru_cache(maxsize=2048)
def choose(n, m):
    _, c = grid(n, m, cost.ROOT).layout
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    unit = geo.geometry_cost(n, k, d, b)+star_cost(n, k, d, b)
    slot = walk_cost(k, d, b)
    # Public layout selection. Any q suffices for the error allocation.
    qs = range(min(8, k), min(k, 40)+1)
    return tuple(min((fixed(n, m, q, second) for q in qs),
                     key=lambda x: score(n, c, x, unit, slot)) for second in (False, True))


@frozen
class LeanGrid(Schedule):
    n: int
    m: int
    sweeps: tuple
    ordering: int = 0

    @cached_property
    def old(self):
        return grid(self.n, self.m, cost.ROOT)

    @property
    def widths(self):
        g, c = self.old.layout
        return dict(**self.old.widths, vertices=(2*g.n+1)*2*c.mode_cap*(c.bits+1))

    def components(self):
        g, c = self.old.layout
        n, k, d, b = self.n, c.mode_cap, c.bits, c.angle_bits
        v = 2*k*(d+1)
        assert n == g.width*self.m and len(self.sweeps) == 2
        # The angle width, maximum entry count, signed histogram, digits,
        # generator and child capacities must obey the inherited allocation.
        assert sum(x.cells for x in self.sweeps) <= g.cells
        assert cost.packed.walk.error_coefficient(k, d)*2*g.cells <= cost.ROOT*(1 << b)
        assert 2*(4*c.steps+3*(c.branches+c.uniform+c.generators)) <= cost.ROOT*(1 << b)
        for second, sweep in enumerate(self.sweeps):
            q, cells, t = sweep.q, sweep.cells, sweep.ticks
            if not t:
                assert cells == 0
                continue
            yield "commands", Commands(n, k, q, cells, t, bool(second)), 1
            yield "routing", PageRoute(n, t, v), 1
            yield "hits", PendingHit(max(1, cells)), t
            yield "geometry", geo.LeanGeometry(n, k, d, b), t
            # Idle suffixes must supply a legal empty pair even on branches
            # with no turn. Mask both read-only vertex words on a fresh tape.
            yield "geometry", ArithmeticAllowance("idle neighbor masks", 2*v), t
            star = LeanStar(n, k, b)
            for gate, copies in retained(star, t, copies=star.widths["logs"]):
                yield "star", gate, copies
            yield "walk", LeanWalk(k, d, b), t*q
        for gate, copies in endpoints(n, v):
            yield "endpoints", gate, copies
        yield "positions", MapPositions(n, c.steps, g.cells), 1
        info = self.old.grid_info
        fees = {"strips": strip_cost(g, c), "transfer": transfer_cost(g),
                "placements": info["placements"], "signed": info["signed"],
                "launches": (info["launches_ct"]+14)//15, "ordering": self.ordering}
        for key, charge in fees.items():
            yield key, ArithmeticAllowance(key, charge), 1

    def operations(self):
        for _, gate, copies in self.components():
            yield gate, copies

    def parts(self, *, star_counter=star_cost):
        """Fast integer traversal with native checks available via gates()."""
        parts = Counter()
        for name, gate, count in self.components():
            if isinstance(gate, geo.LeanGeometry):
                amount = geo.geometry_cost(gate.n, gate.k, gate.d, gate.b)
            elif isinstance(gate, LeanStar):
                amount = star_counter(gate.n, gate.k, (2*gate.n).bit_length(), gate.b)
            elif isinstance(gate, LeanWalk):
                amount = walk_cost(gate.k, gate.d, gate.b)
            else:
                amount = toffoli_class(gates(gate))
            parts[name] += count*amount
        return dict(parts)


@frozen
class Transform(Schedule):
    layout: Layout
    outer: LeanGrid

    @cached_property
    def root(self):
        return hybrid.build(self.layout)

    @property
    def widths(self):
        return self.root.widths

    def operations(self):
        assert self.layout == Layout(self.layout.n, self.outer.m, tight=True)
        assert self.layout.capacity == self.outer.n
        yield self.outer, 1
        for child, copies in self.root.node.children:
            yield hybrid.HybridCall(self.layout, child, self.root.unit), copies


def price(n, m, *, verify=False, outer=None):
    layout = Layout(n, m, tight=True)
    old = hybrid.price(layout)
    if outer is None:
        outer = LeanGrid(layout.capacity, m, choose(layout.capacity, m))
    assert outer.n == layout.capacity and outer.m == m
    assert old["F_split"] == 1 and old["outer"] == outer.old.total()
    parts = outer.parts()
    grid_total = sum(parts.values())
    rest = old["total_class"]-old["outer"]
    if verify:
        assert grid_total == toffoli_class(gates(outer))
        assert grid_total+rest == toffoli_class(gates(Transform(layout, outer)))
    x, y = outer.sweeps
    g, c = outer.old.layout
    return dict(n=n, capacity=layout.capacity, m=m, angle_bits=c.angle_bits,
                q1=x.q, q2=y.q, ticks1=x.ticks, ticks2=y.ticks, cells=x.cells+y.cells,
                vertex_bits=(2*g.n+1)*2*c.mode_cap*(c.bits+1), **parts,
                old_grid=old["outer"], grid=grid_total, speedup=old["outer"]/grid_total,
                children=old["F_base"], non_grid=rest, total=grid_total+rest)


def balanced_grid(n, m, qs, *, richer=True):
    """Alternative clocks on complete-row bands, with the original caps.

    Each public candidate supplies a deterministic schedule controlled by
    the saved seeds. Reject candidates exceeding the old cell allocation,
    even if precision rounding would leave room for more entries.
    """
    g, c = grid(n, m, cost.ROOT).layout
    if g.width*m != n:
        raise ValueError("pass padded capacity")
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    unit = geo.geometry_cost(n, k, d, b)+star_cost(n, k, d, b)
    slot = walk_cost(k, d, b)
    best = result = None
    for q in qs:
        if q > k:
            continue
        choice = adaptive(n, m, q, n+1, richer=richer)
        if choice is None or 2*choice.cells > g.cells:
            continue
        sweep = Sweep(q, choice.cells, choice.pulses)
        amount = 2*score(n, c, sweep, unit, slot)+choice.control
        if best is None or amount < best:
            best = amount
            result = LeanGrid(n, m, (sweep, sweep), choice.control)
    return result
