"""Price one QFT grid against RRZ's published totals and our direct circuit.

The RRZ comparison counts selected Toffoli costs and table space only.
See data/qft_comparison/README.md for the two error conventions and scope.
"""
import argparse
import csv
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from . import gap_logs, packed_table_cost as pt, seed_walk_cost as sw
from . import uniform_particle as walk
from .axial_lookup import generator, read_cost, reprice
from .direct_clifford_cost import direct_cost, kickback_counts
from .direct_kernels import cordic
from .packed_children import _prices, child_cost

DATA = Path(__file__).resolve().parents[1] / "data" / "qft_comparison"
OPERATOR_ERROR = Fraction(1, 1000)
CHANNEL_ERROR = Fraction(1, 10**6)
# The grid's clean operator error is at most 7/16 of the estimator input.
EPSILONS = {"published": OPERATOR_ERROR * 16/7, "internal": CHANNEL_ERROR}

# Rounded totals from https://arxiv.org/pdf/2612.17325v1#page=19, Table 2.
# Each Toffoli, temporary AND and controlled swap counts as one.
RRZ = {
    100: (1.20e8, 2.32e4),
    1_000: (5.10e10, 5.62e4),
    10_000: (2.73e13, 3.04e5),
    100_000: (1.34e16, 2.87e6),
    1_000_000: (6.37e18, 3.25e7),
}


def rotation(v, p, s):
    """CCX and elementary Clifford+T totals for a Young rotation."""
    if v == 1:
        return 0, 0
    gen = generator(v, s, p, False, True)
    tape = read_cost(v, p) if gen.table else cordic(2*s, p, unit=True)
    cost = tape.total if gen.table else tape.cost.total
    kick, _, ccx = kickback_counts(p)
    assert 2*cost + kick.total == gen.rotations
    return 2*tape.ccx + ccx, gen.rotations


def child_rotations(grid, c, s):
    """Match the projected or unrestricted child chosen in packed_children."""
    n, m, w = grid.n, grid.chunks, grid.width
    args = s, c.child_bits, c.weight_bits, c.child_mass_bits, False
    base, row = _prices(w, *args, False, True)
    _, band = _prices(w, *args, True, True)
    items = [(4*m, w, base), (2*m, w, row), (2*m, w, band)]
    items.extend((4*m, v, _prices(v, *args, False, True)[1]) for v in grid.band_caps)
    children = child_cost(n, m, c, tables=True)
    assert sum(mult * price[1] for mult, v, price in items) == children.calls
    assert sum(mult * price[2] for mult, v, price in items) == children.generator_rotation_gates
    total = 0
    for mult, v, (_, calls, price) in items:
        ccx, gates = rotation(v, c.child_bits, s)
        assert calls * gates == price
        total += mult * calls * ccx
    return total, children.generator_rotation_gates


def signed_tables(grid, c):
    """Count each signed table including the adjoint, following signed_cost."""
    n, m = grid.n, grid.chunks
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    total = full_price = last = prefix = prefix_price = 0
    for h, count in pt.run_histogram(grid.width):
        while last < h:
            cap = pt._bucket(last + 1, k)
            end = min(h, cap) if cap < k else h
            price, _, method = pt._table(n, cap, d, b, False, 'fast', True)
            if method == 'retained':
                layout = pt.Layout(cap, d, b, star=False)
                gates = pt.row_plan(layout, area=n, stream=False, left_only=True).gates
            else:
                assert method == 'convolution'
                gates = pt.fast_plan(n, cap, d, b, star=False, relative=False).table
            assert price == gates.total
            prefix += (end - last)*gates.ccx
            prefix_price += (end - last)*price
            last = end
        total += 4*m*count*prefix
        full_price += 4*m*count*prefix_price
    return total, full_price


def particle_walks(g, c):
    """Recover the explicit CCX coefficients from uniform_particle.cost."""
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    if g.walk != "uniform":
        raise ValueError("The Toffoli subtotal only covers the uniform particle walk")
    exact = walk.cost(k, d, g.block, b)
    discounted = walk.cost(k, d, g.block, b, relative=True)
    assert exact.total*g.ticks == g.particles
    # Only the coefficient of those CCXs changes between the two prices.
    delta = exact.logic - discounted.logic
    assert delta % (15-9) == 0
    kicks = g.block*walk.plan(k, d).public_per_particle
    add, _, ccx = kickback_counts(b)
    assert exact.rotations == discounted.rotations == kicks*add.total
    return g.ticks*(delta//(15-9) + kicks*ccx)


def published(n, g, eps):
    # See docs/qft/compiler/seed-walk-cost.md, section 4.
    assert eps*7/16 == OPERATOR_ERROR
    grid = replace(sw.compare(n, g.chunks), cells=g.cells)
    c = sw.precision(grid, eps)
    b, s = c.angle_bits, n.bit_length()+2
    tab = gap_logs.plan(n, c.mode_cap, c.bits, b)
    assert tab.total*g.ticks == g.tables and tab.space <= g.mass_bits
    signed, signed_price = signed_tables(grid, c)
    assert signed_price == g.signed_tables
    child, child_price = child_rotations(grid, c, s)
    action, action_price = rotation(n, b, s)
    assert g.actions == c.generators*generator(n, s, b, False, True).total
    parts = dict(
        star_tables_ccx=tab.gates.ccx*g.ticks,
        signed_tables_ccx=signed,
        young_rotations_actions_ccx=action*c.generators,
        young_rotations_children_ccx=child,
        uniform_walks_ccx=particle_walks(g, c),
    )
    subtotal = sum(parts.values())
    selected = g.tables + g.signed_tables + g.particles + child_price + c.generators*action_price
    assert subtotal*15 <= selected <= g.total
    rrz_gates, rrz_qubits = map(int, RRZ[n])
    return dict(
        n=n, operator_error=float(OPERATOR_ERROR), rrz_toffoli_class_total=rrz_gates,
        rrz_total_qubits=rrz_qubits, **parts, grid_ccx_subtotal=subtotal,
        grid_ccx_subtotal_over_rrz=subtotal/rrz_gates,
        grid_table_qubits_only=g.mass_bits, grid_table_qubits_over_rrz=g.mass_bits/rrz_qubits,
        selected_share_of_grid_clifford_t_budget=selected/g.total,
        chunks=g.chunks, block=g.block, moves=g.moves, ticks=g.ticks,
    )


def internal(n, g, direct):
    return dict(
        n=n, channel_error=float(CHANNEL_ERROR),
        direct_clifford_t_budget=direct.total,
        direct_young_rotation_clifford_t_subtotal=direct.generator_rotation_gates,
        one_grid_clifford_t_budget=g.total, grid_over_direct=g.total/direct.total,
        grid_over_direct_rotations=g.total/direct.generator_rotation_gates,
        grid_table_qubits_only=g.mass_bits, chunks=g.chunks, block=g.block, moves=g.moves,
    )


def compare(layout, *, sweep=False):
    """Reprice a saved layout or repeat the finite Clifford+T search."""
    label = layout["series"]
    eps = EPSILONS[label]
    n = int(layout["n"])
    if sweep:
        direct, g = sw.sweep(n, eps, tables=True)
    else:
        m, q, moves = (int(layout[key]) for key in ("chunks", "block", "moves"))
        g = sw.estimate(n, m, q, moves, eps, tables=True)
        if label == "internal":
            base = direct_cost(n, eps, normalize=True)
            direct = reprice(base, n.bit_length()+2, False, True)
    if label == "published":
        return published(n, g, eps)
    return internal(n, g, direct)


def run(*, sweep=False, output_dir=None):
    with (DATA / "layouts.csv").open(newline="") as f:
        layouts = list(csv.DictReader(f))
    results = {label: [] for label in EPSILONS}
    for layout in layouts:
        label = layout["series"]
        row = compare(layout, sweep=sweep)
        results[label].append(row)
        if label == "published":
            counts = f"{row['grid_ccx_subtotal']:,} grid CCX (partial) / {row['rrz_toffoli_class_total']:,} RRZ"
        else:
            counts = f"{row['one_grid_clifford_t_budget']:,} grid / {row['direct_clifford_t_budget']:,} direct Clifford+T"
        print(f"{label}  n={row['n']:,}  {counts}", flush=True)
        for key in ("chunks", "block", "moves"):
            layout[key] = row[key]

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        results["layouts"] = layouts
        for label, rows in results.items():
            with (output_dir / f"{label}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="repeat the layout search")
    parser.add_argument("--output-dir", type=Path, help="write both comparisons and layouts as CSV")
    args = parser.parse_args()
    run(sweep=args.sweep, output_dir=args.output_dir)
