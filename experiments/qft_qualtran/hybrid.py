"""Qualtran resource graph for the paper recursion with finite subroutines.

A Layout specifies public capacities. Every child and inverse pays its full
cost. The fast search traverses these same edges with integer class counts.
"""
from collections import Counter
from fractions import Fraction
from functools import cached_property, lru_cache

from attrs import frozen
from qualtran.resource_counting import QECGatesCost, get_cost_value

from .. import qft_recursive_cost as cost, qft_recursive_kernels as local
from ..direct_qft_precision_schedule import ceil_log2
from ..qft_base import input_ands
from ..qft_recursive_grid import support
from ..qft_recursive_plan import Call, corner_cap
from .extend import LargeGrid, class_count
from .hybrid_induction import AxialRead, Induction, induction_cost, induction_parts
from .hybrid_kernels import FastCauchy, kernel_cost
from .hybrid_plan import Layout, grid_width, tree
from .logs import split
from .paper import ArithmeticAllowance
from .resources import Schedule, retained, toffoli_class


@lru_cache(maxsize=8192)
def grid(n, chunks, tol):
    return LargeGrid(n, chunks, tol)


def grid_parts(node, tol, root):
    """Use the same hardware as the packed grid, correcting the rank calls."""
    n, m = grid_width(node), node.chunks
    packed = grid(n, m, tol)
    g, c = packed.layout
    s, b = n.bit_length()+2, c.angle_bits
    # LargeGrid deduplicates orientation changes via ranked_caps. The
    # paper schedule instead calls all w//i ranks including singletons.
    extra_digits = cost.digits(node)-g.digits
    assert extra_digits >= 0
    errors = 4*c.steps+3*(c.branches+c.uniform+extra_digits+c.generators)
    assert 2*errors <= tol*(1 << b)
    assert cost.packed.walk.error_coefficient(c.mode_cap, c.bits)*2*g.cells <= tol*(1 << b)
    extra_transfer = (sum(t*support(n, child.b, s) for child, t in node.children
                          if child.op == "F") - 8*m*support(n, g.width, s)
                      - 4*m*sum(support(n, v, s) for v in g.band_caps))
    assert extra_transfer >= 0
    extra_launch = extra_digits*(cost.packed.sw.kickback_cost(b).total+500*s+4*(b+1))
    # Round the incremental elementary-gate budget upwards.
    extra = extra_transfer+(extra_launch+14)//15
    yield packed, 1
    yield ArithmeticAllowance("grid allowances and extra ranks",
                              sum(packed.allowances().values())+extra), 1
    if not root:
        yield ArithmeticAllowance("rank-to-permutation interface", s*n*(16*n+1000)), 1


@lru_cache(maxsize=16384)
def merge_parts(merge, d, bits):
    """Public ribbon ports, once per crossing. Convert once per merge boundary."""
    counts = Counter()
    for k, turns in merge.pairs():
        counts[k] += turns
    assert sum(counts.values()) == merge.ribbons
    calls = Counter({FastCauchy(k, d, bits): t for k, t in counts.items()})
    for h, v, x, y in merge.bands:
        # Orientation and lengths are determined by the unchanged schedule.
        # Reserve the more costly of the two fixed port banks per band.
        prices = []
        for count, length in ((h, x), (v, y)):
            if count:
                k = min(merge.cap, length)
                reps = count*length
                prices.append((reps*kernel_cost(k, d, bits, True), k, reps))
        if prices:
            _, k, reps = max(prices)
            calls[FastCauchy(k, d, bits, True)] += 2*merge.visits*reps
    scatter = min(8*local.join(2*merge.slots, 12*d), 128*d*merge.slots**2)
    calls[ArithmeticAllowance("strip scatter", scatter)] += merge.visits
    return tuple(calls.items())


def exchange_parts(node, bits):
    ex, b, n = node.exchange, node.call.b, node.call.area
    d = (2*n+2).bit_length()
    controls = cost.extract(node, d, False).gates
    controls += local.uniform(cost.digits(node), d, bits+2).gates
    yield "index", ArithmeticAllowance("index extraction and digits", controls), 1
    copies = len(ex.pieces)
    if ex.adjacent:
        # Young gates in these expanded merges are in node.switches.
        rounds = 2*ex.ordinary.blocks-2
        yield "ordinary", ArithmeticAllowance("expanded merge controls",
                                              rounds*32*b*d*d+16*ex.ladder*d), 1+copies
    else:
        for merge, factor in ((ex.ordinary, 1), (ex.active, copies)):
            if factor:
                for gate, count in merge_parts(merge, d, bits):
                    yield "ordinary", gate, factor*count
    if copies:
        k = corner_cap(n)
        yield "virtual", FastCauchy(k, d, bits), ex.rectangles
        boxes = ex.width*ex.ordinary.blocks
        yield "virtual", FastCauchy(min(ex.z, ex.width), d, bits, True), 4*boxes*copies
        control = 512*d*k*ex.rectangles+copies*(16*local.join(4*boxes, 12*d)+256*ex.ell*k*d)
        control += 64*d*ex.ell*sum(ex.pieces)
        yield "virtual", ArithmeticAllowance("virtual movement and signs", control), 1


@frozen
class HybridCall(Schedule):
    layout: Layout
    call: Call
    unit: Fraction

    @cached_property
    def node(self):
        return self.layout.node(self.call)

    @property
    def widths(self):
        c = self.call
        w = c.b*(2*(c.area or c.b)+2).bit_length()
        if c.op == "F":
            return dict(size=c.b.bit_length(), permutation=w, tableaux=2*w, partition=w)
        if c.op == "P":
            return dict(permutation=w, boxes=2*w)
        return dict(boxes=2*w)

    def local(self):
        c, node = self.call, self.node
        root = c == self.layout.root
        b, n = c.b, c.area
        if c.op == "F":
            tol = cost.ROOT if root else cost.slots(node)*self.unit
            if node.terminal:
                if root:
                    tol += cost.TAIL
                    yield "index", ArithmeticAllowance("one-line to digits", input_ands(b)), 1
                yield "induction", Induction(b, ceil_log2(1/tol)), 1
            else:
                for gate, count in grid_parts(node, tol, root):
                    yield "outer" if root else "inner_grid", gate, count
            return
        bits = max(16, ceil_log2(1/self.unit))
        if node.switches:
            # Skew intervals have no small standard-tableau prefix guarantee.
            # Keep the full ambient gap range. Retain the read over the kick.
            read = AxialRead(n-1, bits+3)
            # Each angle bit is copied once. Avoid enumerating the entire
            # Clifford lookup mask just to recover this width in class sums.
            for gate, count in retained(read, node.switches, copies=read.bits):
                yield "young", gate, count
            d = (2*n+2).bit_length()
            fee = 12*d+4*(bits+2)+24
            yield "young", ArithmeticAllowance("gap and controlled kick", fee), node.switches
        if c.op == "P":
            control = local.action_controls(c, node.terminal, False).gates
            if not node.terminal:
                control += local.benes_pad(b, n, False).gates
            yield "controls", ArithmeticAllowance("permutation controls", control), 1
        if node.exchange:
            yield from exchange_parts(node, bits)

    def operations(self):
        for child, copies in self.node.children:
            yield HybridCall(self.layout, child, self.unit), copies
        for _, gate, count in self.local():
            yield gate, count


def build(layout):
    rows = tree(layout)
    units = sum(cost.slots(node)*copies for node, copies, _ in rows[:-1])
    return HybridCall(layout, layout.root, cost.TAIL/max(1, units))


@lru_cache(maxsize=16384)
def fast(gate):
    if isinstance(gate, Induction):
        return induction_cost(gate.b, gate.bits)
    if isinstance(gate, FastCauchy):
        return kernel_cost(gate.k, gate.d, gate.error_bits, gate.delete)
    if isinstance(gate, AxialRead):
        return split(gate.bound, gate.bits)[0]
    if isinstance(gate, ArithmeticAllowance):
        return gate.ccx
    return class_count(gate)


COMPONENTS = ("outer", "inner_grid", "induction", "young", "controls", "index", "ordinary", "virtual")


def price(layout, *, verify=False):
    root = build(layout)
    sums, calls = Counter(), Counter()
    subs = Counter()
    for node, copies, depth in tree(layout):
        gate = HybridCall(layout, node.call, root.unit)
        calls[node.call.op+("_base" if node.terminal else "_split")] += copies
        if node.exchange:
            subs["extreme_ties"] += copies*len(node.exchange.pieces)
        for name, child, count in gate.local():
            amount = copies*count
            sums[name] += amount*fast(child)
            if isinstance(child, Induction):
                parts = induction_parts(child.b, child.bits)
                subs["induction_young"] += amount*parts.young
                subs["induction_growth"] += amount*parts.growth
                subs["induction_controls"] += amount*parts.control
                subs["prior_induction"] += amount*parts.prior
            if isinstance(child, LargeGrid):
                subs["grid_graph"] += amount*fast(child)
            if isinstance(child, ArithmeticAllowance):
                subs["explicit_allowances"] += amount*child.ccx
    total = sum(sums.values())
    if verify:
        full = get_cost_value(root, QECGatesCost())
        assert total == toffoli_class(full), (total, toffoli_class(full))
    keys = ("F_split", "F_base", "P_split", "G_split", "B_split")
    details = ("extreme_ties", "grid_graph", "explicit_allowances", "prior_induction",
               "induction_young", "induction_growth", "induction_controls")
    return dict(n=layout.n, capacity=layout.capacity, m=layout.m, inner=layout.inner,
                exchange=layout.exchange, tight=layout.tight, repeat=layout.repeat,
                adjacent=layout.adjacent, depth=max(r[2] for r in tree(layout)),
                tail_units=int(cost.TAIL/root.unit), **{k: calls[k] for k in keys},
                **{k: sums[k] for k in COMPONENTS}, **{k: subs[k] for k in details},
                total_class=total)
