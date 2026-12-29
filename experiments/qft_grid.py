"""Combine the measured-AND kernels with capacity-controlled induction.

This is an analytical budget, including construction allowances. The peak
reported is for named components only. See data/qft_optimized/README.md.
"""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt
from pathlib import Path

from . import qft_placement, qft_table_tradeoff as tabs, qft_walk_tradeoff as walk
from . import seed_walk_cost as sw
from .compare_qft import DATA as OLD, EPSILONS
from .direct_clifford_cost import gradient_counts, kickback_counts
from .direct_qft_precision_schedule import ceil_log2
from .qft_base import DATA, SIZES
from .qft_interface import costs as interface_costs
from .qft_recursion import _schedule, allowance

EPS = EPSILONS["published"]


def update_corners(x, y, c):
    """Add the box at c. Interchange x and y to remove a box."""
    left, right = set(x), set(y)
    left.remove(c)
    right.add(c)
    for z in (c-1, c+1):
        if z in right:
            right.remove(z)
        else:
            left.add(z)
    return tuple(sorted(left)), tuple(sorted(right))


def rows_from_contents(contents):
    """One-based rows of a standard tableau from its successive diagonals."""
    return tuple(contents[:i+1].count(c)+max(0, -c) for i, c in enumerate(contents))


def uniform_split(m, prefix, remaining):
    """Number of valid leaves on each side of a binary digit split."""
    half = 1 << (remaining-1)
    size = max(0, min(2*half, m-2*half*prefix))
    return min(size, half), max(0, size-half)


def waves(m):
    """Least odd c >= (11/7) sqrt(m) for an m-way uniform launch."""
    if m < 2:
        raise ValueError("need at least two letters")
    return (1+isqrt((121*m-1)//49)) | 1


@lru_cache(maxsize=4096)
def level_blocks(v):
    """Intervals with constant corner capacity, waves, and padded digit width."""
    start, result = 2, []
    while start <= v:
        k = (isqrt(8*(start-1)+1)+1)//2
        c = waves(start)
        end = min(k*(k+1)//2, 1 << (start-1).bit_length(), 49*c*c//121, v)
        result.append((start, end, k, c))
        start = end+1
    return tuple(result)


def _growth(w, v, b):
    """RRZ Grow integer programs. Bound their ANDs without Qualtran."""
    cap = (isqrt(8*(v-1)+1)+1)//2
    word = b + ceil_log2(v*(cap-1)) + 2
    z = b+3
    while z < b+3+ceil_log2(z+2):
        z += 1
    f = b+2+(ceil_log2(v*(z+2)**2)+1)//2
    # Two absdiffs, full schoolbook multiply, nonrestoring divide, mux.
    step = 6*(w+1) + w*(3*word+w) + word
    # Two restoring square roots and one vectoring CORDIC, with endpoints.
    angle = 2*(f+1)*(2*f+10) + (z+2)*(2*(f+4)+z+3) + 20*(f+z+6)
    return word, step, angle


@dataclass(frozen=True)
class Child:
    young: int
    growth: int
    control: int
    lookup_cx: int
    controlled_h: int
    bits: int

    @property
    def total(self):
        return self.young+self.growth+self.control


@lru_cache(maxsize=8192)
def child(v, epsilon):
    """All public levels execute. The actual active size can be quantum."""
    if v < 1 or epsilon <= 0:
        raise ValueError("invalid child capacity or accuracy")
    if v == 1:
        return Child(0, 0, 100, 0, 0, 0)
    w = (2*v).bit_length()
    attempted = slots = turns = pairs = rows = ch = norm = 0
    for l, h, k, c in level_blocks(v):
        count = h-l+1
        attempts = c*count
        attempted += attempts
        slots += attempts*k
        norm += attempts*(isqrt(k-1)+1)
        turns += attempts*(l+h-2)//2
        pairs += count*k*(k-1)
        rows += count*k
        ch += attempts*(h-1).bit_length()
    # Both Young and public Mix use nearest words in turns. RRZ's Grow
    # has error <=0.67 ulp per slot. All three use a single gradient.
    b = max(8, ceil_log2((4*(turns+attempted+ch)+5*norm)/epsilon))
    word, step, angle = _growth(w, v, b)
    growth = 4*pairs*step + rows*(8*word+2*angle) + slots*(12*w+4*b+24)
    # Prefix-specific read for sigma_i. Bound gaps by i, round its public
    # maximum up to a binary endpoint (never beyond v-1).
    later = young = lookup_cx = 0
    for l, h, k, c in reversed(level_blocks(v)):
        width = (h-1).bit_length()
        table = tabs._read(min(v-1, (1 << width)-1), b)
        uses = (h-l+1)*later + c*(h-l+1)*(h-l+2)//2
        young += uses*(table.toffoli+12*w+4*b+24)
        lookup_cx += uses*table.cx
        later += (h-l+1)*c
    # Static i=1 is also charged. Prefix tree Mix, validity tests, enabled
    # reflections, added-box copy, rank/shape updates and row-word I/O.
    control = (attempted*(40*w+4*b+80) + ch*(6*w+4*b+16) + sum(interface_costs(v)))
    return Child(young, growth, control, lookup_cx, ch, b)


@lru_cache(maxsize=512)
def children(n, m, epsilon=EPS):
    grid, c = _schedule(n, m, epsilon)
    parts = []
    for v in (grid.width, grid.width) + grid.band_caps:
        eta = epsilon*allowance(v)/(8*c.child_steps)
        parts.append(child(v, eta))
    assert 4*m*sum(allowance(v) for v in (grid.width, grid.width)+grid.band_caps) == c.child_steps
    return Child(*(4*m*sum(getattr(z, key) for z in parts) for key in
                   ("young", "growth", "control", "lookup_cx", "controlled_h")),
                 max(z.bits for z in parts))


@lru_cache(maxsize=256)
def _local(n, m, epsilon=EPS):
    grid, c = _schedule(n, m, epsilon)
    s, k, d, b = n.bit_length()+2, c.mode_cap, c.bits, c.angle_bits
    f = sw.dynamic_cost(n)
    gather = sw._window(n, k, d)[0]
    start = 8*n*f.move+2*c.runs*f.boundary+4*(d+1)
    turn = f.cell+2*gather
    move = f.move-sw._window(2*n, k, d)[0]+gather
    geom = sw.open_cell_cost(k, d, k, b)
    conversion = geom.total+2*geom.geometry+2000*s*k
    transfer = (sw.extraction_cost(n, m).total
                + c.uniform*(sw.kickback_cost(b).total+500*s+4*(b+1)))
    assert grid.cells*8*walk.error_coefficient(k, d) <= epsilon*(1 << b)
    return start, turn, move, conversion, transfer


def _ticks(n, m, q, moves):
    return sum(sw.limits(n, m, q, moves, side).pulses for side in (False, True))


def decoder(n, moves, retain):
    """ANDs per tick and number of records kept before erasure."""
    s = n.bit_length()+2
    # V scan, H scan, B more equality-controlled two-word reads.
    one_pass = n*s*(24+24+4*moves)
    return (one_pass, n) if retain else (2*one_pass, isqrt(n-1)+1)


def boundaries(grid, c):
    """Separate the elementary gate allowance from explicit CCX budgets."""
    n, s = grid.n, grid.n.bit_length()+2
    slots = c.steps+grid.cells
    old = 100000*s*c.run_squares + 1000*s*n*slots
    remaining = sw.boundary_cost(grid, c)-old
    assert remaining >= 0
    # Four transfers per pair, plus prefix counts and identifiers per slot.
    adapters = (32*n+256)*s*slots
    return remaining, qft_placement.budget(s, c.run_squares), adapters


@lru_cache(maxsize=32)
def _options(n, m):
    k = _schedule(n, m, EPS)[1].mode_cap
    return tuple((B, q, _ticks(n, m, q, B)) for q in range(1, k+1) for B in range(1, 17))


def _layout(n, m, star, retain, fixed, epsilon, *, options=None):
    grid, c = _schedule(n, m, epsilon)
    k, d, b, s = c.mode_cap, c.bits, c.angle_bits, n.bit_length()+2
    start, turn, move, conversion, transfer = _local(n, m, epsilon)
    hits = max(sw.limits(n, m, k, 2, side).cells for side in (False, True))
    particle = walk.cost(k, d, 1, b).toffoli

    def candidate(moves, q, ticks):
        route = start+ticks*(turn+(moves+1)*move)
        clock = ticks*(70*hits+10000*s*s)+20000*s*n*n
        geo = conversion*ticks
        scan, _ = decoder(n, moves, retain)
        cost = ticks*(star.toffoli+particle*q+scan)+(clock+route+geo)//15
        return cost, q, moves, ticks, route, clock, geo

    if fixed is not None:
        B, q = fixed
        return candidate(B, q, _ticks(n, m, q, B))
    if options is None:
        options = _options(n, m)
    return min(candidate(*option) for option in options)


def grid_row(n, m, retain, fixed=None, *, epsilon=EPS):
    grid, c = _schedule(n, m, epsilon)
    k, d, b, s = c.mode_cap, c.bits, c.angle_bits, n.bit_length()+2
    star = tabs.star(n, k, d, b, retain=retain)
    _, q, moves, ticks, route, clock, geo = _layout(n, m, star, retain, fixed, epsilon)
    particles = walk.cost(k, d, q, b)
    strip = tabs.signed_grid(grid, c, retain=retain)
    band = children(n, m, epsilon)
    table = tabs._read(n-1, b+1)
    _, kick_cx, kick_ccx = kickback_counts(b)
    actions = (table.toffoli + kick_ccx)*c.generators
    # Each unknown 15-gate CCX consumes at least 15 units of the ordinary
    # Clifford+T account. These are component budgets, not a best-fit conversion.
    boundary, placements, adapters = boundaries(grid, c)
    rest = dict(boundary=boundary, routing=route, clock=clock,
                geometry=geo, transfers=_local(n, m, epsilon)[-1], action_controls=5000*s*c.generators)
    allowance_ct = sum(rest.values())
    scan_per_tick, records = decoder(n, moves, retain)
    scan = ticks*scan_per_tick
    components = dict(star=ticks*star.toffoli, signed=strip.toffoli, decoder=scan,
                      placements=placements, adapters=adapters,
                      walks=ticks*particles.toffoli, actions=actions,
                      child_young=band.young, child_growth=band.growth, child_control=band.control)
    local = ticks*(star.t+particles.t_count) + strip.t
    ts = (local + 4*scan + 7*(actions+band.total+placements+adapters)
          + 2*band.controlled_h + allowance_ct)
    cx = (ticks*(star.two_qubit+particles.two_qubit) + strip.two_qubit
          + (table.two_qubit+kick_cx+6*kick_ccx)*c.generators + allowance_ct
          + 32*(scan+placements+adapters)+64*band.total+band.lookup_cx+band.controlled_h)
    subtotal = sum(components.values())
    return dict(n=n, policy="retain" if retain else "stream", chunks=m, block=q,
                moves=moves, ticks=ticks, grid_bits=b, child_bits=band.bits,
                **components, **{key+"_clifford_t": value for key, value in rest.items()},
                subtotal=subtotal, residual_class=allowance_ct//15,
                total_class=subtotal+allowance_ct//15, t_budget=ts, two_qubit_budget=cx,
                star_walk_qubits=star.qubits+particles.qubits, signed_qubits=strip.qubits,
                frontier_qubits=sw.dynamic_cost(n).persistent_bits,
                pending_qubits=max(sw.limits(n, m, q, moves, side).cells for side in (False, True)),
                decoder_ands_per_tick=scan_per_tick, decoder_records=records)


def benchmark(sweep=True):
    with (OLD/"published.csv").open(newline="") as stream:
        old = {int(r["n"]): r for r in csv.DictReader(stream)}
    with (DATA/"base.csv").open(newline="") as stream:
        base = {int(r["n"]): r for r in csv.DictReader(stream)}
    for n in SIZES:
        for retain in (False, True):
            original = old[n]
            if sweep:
                candidates = (grid_row(n, m, retain) for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32))
                row = min(candidates, key=lambda r: r["total_class"])
            else:
                fixed = (int(original["moves"]), int(original["block"]))
                row = grid_row(n, int(original["chunks"]), retain, fixed)
            # Certified preparation shared by the children and the grid.
            bits = max(row["grid_bits"], row["child_bits"])
            prep, prep_cx = gradient_counts(bits, EPS)
            row["gradient_clifford_t"] = prep.total
            row["gradient_t"] = prep.t_count
            row["gradient_cx"] = prep_cx
            row["t_budget"] += prep.t_count
            row["two_qubit_budget"] += prep_cx
            rrz = int(base[n]["rrz_class"])
            row.update(rrz_class=rrz, over_rrz=row["total_class"]/rrz,
                       old_partial=int(original["grid_ccx_subtotal"]))
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true", help="use the historical layouts")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    results = []
    for r in benchmark(not args.fixed):
        print(r["n"], r["policy"], r["chunks"], r["block"], r["moves"], r["over_rrz"], flush=True)
        results.append(r)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/("fixed.csv" if args.fixed else "grid.csv")).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
