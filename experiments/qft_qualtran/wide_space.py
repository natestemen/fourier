"""Logical memory plan for the one-level lean grid (an estimate).

Keep all immutable shape computations until the unsorts, plus the two
ordinary arrays, strip slots, vertices, and one shared gradient. Stage
scratch is reused. Within *one* forward Boolean description keep every
sort, scan and temporary product until copy-out and reversal. The other
description then uses the same pool to erase the old representation.
The two regions, sequential calls and adjacent generators reuse scratch.
No qubits for gate synthesis, classical masks or error correction.

The exact local tape convention is BooleanBloq.my_static_costs: ports,
private work and a distinct wire per AND. For unported word scans we
reserve registers for a fresh result, ripple carries and AND targets
(3s+1 per s-bit addition including the initial carry). Comparisons need
2s and equality at most 3s. Control-only constants can use wiring.
This is a storage choice for the analytical parts of the schedule, not
a decomposition-derived total or a lower bound on other implementations.
"""
from functools import lru_cache
from math import isqrt
from types import SimpleNamespace

import numpy as np
from snqft.grow import GrowWidths, oracles
from snqft.reversible import compile_program

from .. import qft_table_tradeoff as tables
from ..direct_qft_precision_schedule import ceil_log2
from ..stream_masses import _alignment, _network_size
from . import hybrid, hybrid_induction, lean_geometry as geo, wide_star
from .benchmark import qubits
from .boolean import BooleanBloq
from .boundary import ScanStep
from .decoder import Directory
from .lean_route import Compact, OrderedCopy, levels, pad, tape_passes
from .lean_star import LeanStar
from .lean_walk import LeanWalk
from .tight_clock import _control


def endpoint_floor(n, k, d):
    """Physical ports and all retained products of ONE existing endpoint sort."""
    s = n.bit_length()+2
    return qubits(OrderedCopy(pad(6*n), 4*k*(d+1)+16*s, 8*s))


def _pass(size, s):
    # A distinct pair of banks is reserved per join. Even the segmented
    # scans have dedicated input/output buffers in this allocation.
    return (qubits(OrderedCopy(size, 16*s, 8*s))
            +20*size*qubits(ScanStep(2*s)))


@lru_cache(maxsize=256)
def star_space(n, k, b):
    """Closed LeanStar tape count, rounding odd-table signs upward.

    Every monomial product has one work wire and one AND target. Long
    rows use one work wire and one selected product per bit instead.
    The odd exponent correction reserves subtraction even for additions,
    overestimating by e bits per positive odd-table pair.
    """
    gate = LeanStar(n, k, b)
    layout, frac = gate.layout
    f, d, e, size = k.bit_length(), layout.d, layout.e, layout.nodes
    w = frac+e
    bank = pad(k)+pad(k-1)
    swaps = _network_size(k)+_network_size(k-1)
    # Shift and enable subtractions, copies and two accumulator banks,
    # alignment products and final rounding additions.
    fixed = (sum(gate.widths.values())+k*(5*f+1)+(bank+swaps)*(d+w)
             +size*w+size*(3*w+1))
    bounds, counts = wide_star.histogram(n, k)
    a = wide_star._length(bounds)
    r = wide_star._length(a)
    reduced = (bounds-1)//2
    direct = wide_star._split(bounds, a, w)
    odd = wide_star._split(reduced, wide_star._length(reduced), w)
    use_odd = odd+a*(1+r)+e < direct
    # Odd address: trailing-zero scan, barrel shift including zero
    # padding, and signed exponent correction. Each pair also uses a
    # difference, masked gap, lookup result and two fresh additions.
    lookup = np.where(use_odd, 2*odd+2*a*(1+r)+(1 << r)+5*e+1, 2*direct)
    pairs = 6*a+1+w+2*(3*w+1)+lookup
    return fixed+sum(int(p)*int(c) for p, c in zip(pairs, counts, strict=True))


@lru_cache(maxsize=512)
def _signed(n, k, d, b):
    """Reserve either implementation for the largest strip, one at a time."""
    if k == 1:
        return 0
    bits, e = b+tables.GUARD, (4*d+4).bit_length()
    width = bits+e+(2*k-1).bit_length()+3
    layout = SimpleNamespace(k=k, d=d, nodes=2*k, star=False, mass=bits+e)
    _, fresh = _alignment(layout, n, True)
    # Bound any direct/odd read via the direct AND count at full span.
    # Indicators+selected rows are <= twice that count plus the output
    # and a constant wire per unary tree. Also reserve the odd shift.
    work = d*(1+d.bit_length())+e
    read = 2*tables._read(2*n, width).ands+2*width+2+4*work+2*width+8
    pairs = k*k+k*(k-1)//2
    rebuild = (fresh+k*width+pairs*(4*d+3+read+2*(2*width+1))
               +tables._sampler(k, d, b).qubits)
    return max(rebuild, tables.incremental(n, k, d, b, k).qubits)


@lru_cache(maxsize=128)
def _walk(k, d, b):
    """One simultaneous copy of each launch tape, even if mutually exclusive."""
    gate = LeanWalk(k, d, b)
    scratch = 0
    for child, _ in gate.operations():
        if isinstance(child, BooleanBloq):
            scratch += qubits(child)
        elif hasattr(child, "operations"):  # fallback ParticleWalk
            scratch += sum(qubits(c) for c, _ in child.operations() if isinstance(c, BooleanBloq))
    # Zero-test ladder, gradient addend and carries, offset arithmetic,
    # validity and rank predicates. Signal pools are counted per slot.
    r, f = (k-1).bit_length(), k.bit_length()
    extra = gate.widths["signal"]+2*(b+2)+2*(r+6)+10*f+2*r*r+32+4*r
    return scratch+extra, gate.widths["signal"]


def _cell(n, k, d, b, slots):
    # Retained neighbor data and a live star. Reserve both conversions,
    # digits and a walk even where some scratch can be reused. For the
    # geometry scans provision result, carry and retained product per
    # bit operation, including bypass switches. This is a word-scan
    # estimate, not an exact profile for the XOR-heavy geometry tapes.
    walk, signal = _walk(k, d, b)
    geo_cost = geo.geometry_breakdown(n, k, d, b)
    geometry = 3*sum(geo_cost.values())+sum(geo.LeanGeometry(n, k, d, b).widths.values())
    return geometry+star_space(n, k, b)+walk+slots*signal


def _sweep(n, c, sweep, second):
    s, k, d, b = n.bit_length()+2, c.mode_cap, c.bits, c.angle_bits
    q, cells, ticks = sweep.q, sweep.cells, sweep.ticks
    if not ticks:
        return 0
    # A Directory processes its Span subroutine sequentially. Retain all
    # six joined descriptions, the command words and scalar control fields.
    commands = (qubits(Directory(s, n, k, q, n+1, second))
                +sum(count*_pass(size, s) for size, count in tape_passes(n, cells, ticks))
                +ticks*12*(s+3*s+1))
    # Precompute every parent mask and page ID. At run time one child
    # per depth is open. Reserve full padded child buffers at each depth,
    # even where in-place compaction can reuse an ancestor's payload.
    routes = 0
    for count, size, p, controls in levels(n, ticks):
        routes += count*(3*controls+8*(d+1))
        routes += qubits(Compact(size, p*2*k*(d+1)))
    return commands+routes+_cell(n, k, d, b, q)


def _positions(n, g, c):
    # One of eight descriptions, with both a dense word and a hit join.
    s = n.bit_length()+2
    maps = 64*_pass(pad(6*n), s)+2*_pass(pad(g.cells+n), s)
    banks = qubits(Compact(pad(c.steps), 4*s))+qubits(Compact(pad(g.cells), 2*s))
    # Per slot keep a prefix and rank adder, address and validity test.
    return maps+banks+(c.steps+g.cells)*(2*(3*s+1)+s+2*s)


def _boundary(n, g, c, floor):
    s, k = n.bit_length()+2, c.mode_cap
    # All eight marker joins at a boundary through endpoint copy-out.
    markers = 8*(floor+20*pad(6*n)*qubits(ScanStep(2*s)))
    # One occupied path of <=2n boxes. Each of two toggle changes at
    # 2K positions uses >, equality, 3 muxes and 6 conjunctions. Four
    # word operations per box form/mask the two change keys.
    path = 2*n*(4*k*(2*s+3*s+6*s+12)+4*(3*s+1))
    # StripIntervals: one run at a time, with two padded lists, merge
    # decisions, prefix workspace and two residue endpoints per slot.
    from .lean_boundary import interval_cost
    cap = min(k, g.width)
    intervals = 3*interval_cost(k, cap, s)+(4*k+3*cap)*s
    # Two placement arrays, length masks and insertion borrow chain.
    placement = (2*g.width+1)*s+2*s
    return markers+max(path, intervals+placement+_signed(n, cap, c.bits, c.angle_bits))


@lru_cache(maxsize=512)
def _program_size(kind, w, b):
    # Fresh wire per Boolean node, ignoring RRZ's dead-wire overwrites.
    return compile_program(kind, w, b, keep=False).nodes


def _angle_read(bound, bits):
    """AxialRead with unary trees, one row per high address and one target."""
    a = bound.bit_length()
    _, high = hybrid_induction.split(bound, bits)
    low = a-high
    rows = 1+(bound >> low)
    return (a+bits+2*((1 << low)+(1 << high))-2
            +rows*bits+(rows+1)*bits*bool(high))


def _children(n, m):
    """One-level Layout(tight=True), rank and chunk calls run serially."""
    root = hybrid.build(hybrid.Layout(n, m, tight=True))
    precision = max(16, ceil_log2(1/root.unit))+3
    # P actions are the direct adjacent ladder, no exchange descendants.
    # Keep two coordinate words per slot, the one-line permutation and
    # digits. Use a single rank conversion chain, read, kick and carry.
    s = (4*n+2).bit_length()
    action = 4*n*s+3*s+_angle_read(2*n-1, precision)+2*precision
    induction = 0
    for child, _ in root.node.children:
        if child.op != "F" or child.b <= 1:
            continue
        v, d = child.b, (2*child.b).bit_length()
        bits = ceil_log2(1/(hybrid.cost.allowance(v)*root.unit))
        old, g, _, _ = hybrid_induction._schedule(v, bits)
        precision = max(precision, old.bits)
        k = (isqrt(8*v+1)+1)//2
        widths = GrowWidths.of(v, g, d)
        # RRZ GrowthAngles workspace: chain/tails + largest program.
        program = max(_program_size(o.kind, o.w, o.b)+int(o.signature.n_qubits())
                      for o in oracles(widths))
        grow = k*widths.word+program
        # Young, Mix, level enable and zero-test scratch. The corner
        # conversion ranks a single survivor at a time on the old lists.
        young = _angle_read(v-1, old.bits)+2*old.bits+4*d
        shape = (k+4)*(2*d+3*d+1+3*d+d)
        # Digits, contents, output tableaux and partition, two pairs
        # of old/new corner lists and cached weights/angles of one level.
        held = 6*v*d+4*k*(d+1)+k*(g+widths.word)+d+1
        induction = max(induction, held+max(grow, young, shape))
    return max(induction, action), precision


def _ordering(n, m, w, s, ordering):
    """Rough allocation for tight_clock._control, both axes and all candidates.

    LeanGrid stores the gate budget, not the LP witness. Recover compatible
    public band and candidate counts from its integer formula. Use the
    largest workspace if ambiguous. The two proposal families have
    13*24*6 and 6*12*3 choices before deduplication.
    """
    def extra(bands, count):
        # A 2s-by-2s normalized_masses._multiply has 2s*(4s-1)
        # products and as many work bits plus 2s carry seeds.
        mul = 4*s*(4*s-1)+2*s
        # Two score products, two 4s-bit sums, minimum and two endpoints.
        scores = 2*m*bands*count*(2*mul+2*(12*s+1)+8*s+2*s)
        b = m*bands
        depth = (b*b-1).bit_length()
        pairs = (1 << depth)*depth*(depth+1)//4
        # Ratios compare two products. Save the comparison and swap
        # controls on 8s-bit records, plus two prefix/independent slope
        # comparisons per pair of bands.
        sort = (pairs+2*b*b)*(2*mul+8*s+8*s)
        # Rank V slots by (length,label), one counter per comparison.
        # Assign both ways to <=2w static columns by equal-rank lookup.
        # Keep each slot's two names, reusing them at both boundaries.
        vertical = 2*m*(w*w*(4*s+3*s)+2*w*w*(3*s+2*s))
        # Rank bands, propagate selected keys and lengths to each box.
        mapping = 2*(b*b*(4*s+3*s)+n*b*(3*s+2*s))
        return scores+sort+vertical+mapping

    if not ordering:
        return 0
    witnesses = []
    for bands in range(1, w.bit_length()+3):
        base = _control(n, m, bands, 0)
        count, rem = divmod(ordering-base, _control(n, m, bands, 1)-base)
        if not rem and 0 < count <= 13*24*6+6*12*3:
            witnesses.append(extra(bands, count))
    if not witnesses:
        raise ValueError("unrecognized adaptive control budget")
    return max(witnesses)


def _shapes(n, m, w, s, ordering):
    """Retain dense rank histories on both axes until after the unsorts."""
    # Assign labels by row intervals (two compares, join, offset mask),
    # rank by three words and increment, scatter via equality and four
    # masked fields. The four seed row/column arrays and row prefixes
    # are separate from the global input/output words.
    seed = 2*m*(w*w*((4*s+2+s)+(6*s+3*s)+(3*s+4*s))+w*(4*s+3*s+1))
    # Stable rank of each position and each band uses a three-word
    # comparison, one prefix increment and inverse equality lookup.
    bands = m*(w.bit_length()+2 if ordering else w.bit_length())
    groups = 2*(n*n+bands*bands)*(6*s+3*s+3*s)
    return seed+groups+_ordering(n, m, w, s, ordering)


def estimate(outer):
    """Dictionary of logical peak and stage totals for a LeanGrid.

    The stage totals each include the same resident pool. Never add
    those totals together. The endpoint floor refers only to the chosen
    retained OrderedCopy implementation and is included in 'boundary'.
    """
    n, m = outer.n, outer.m
    g, c = outer.old.layout
    if n != m*g.width or len(outer.sweeps) != 2:
        raise ValueError("expected padded root capacity and two sweeps")
    s, w = n.bit_length()+2, g.width
    floor = endpoint_floor(n, c.mode_cap, c.bits)
    children, gradient = _children(n, m)
    # Retain the full published outer signature, including old frontier
    # registers, and extend the single gradient to the largest precision.
    # Ordinary partner/box arrays and root external registers are separate.
    ports = (sum(outer.widths.values())+max(0, gradient-c.angle_bits-2)
             +6*s*n+4*n*(2*n+2).bit_length()+n.bit_length())
    resident = ports+_shapes(n, m, w, s, outer.ordering)
    # One supported action. Three live rank routes keep equality histories
    # and two word masks, plus two prefix ladders and a pair of g/box arrays.
    # Relabel outside partners into a fresh bank one comparison at a time.
    # Full-width unsorts have no subset or pending matching to gather.
    transfer = (3*3*s+2*s+1)*w*w+2*w*(3*s+1)+6*w*s+n*s
    stages = dict(boundary=_boundary(n, g, c, floor), positions=_positions(n, g, c),
                  sweep=max(_sweep(n, c, x, bool(i)) for i, x in enumerate(outer.sweeps)),
                  extraction=children+transfer)
    peak = max(stages, key=stages.get)
    return dict(qubits=resident+stages[peak], peak_stage=peak, endpoint_floor=floor,
                resident_qubits=resident,
                **{key+"_qubits": resident+value for key, value in stages.items()})
