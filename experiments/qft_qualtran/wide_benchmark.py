"""Exact integer sums of the existing finite QFT resource schedules.

Reuse the earlier public choices through 10,000. At additional points
choose the cheapest tested full transform, then use the very same
layout and pulse counts to estimate space. No fitted power law.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..packed_pulses import limits as relaxed
from . import hybrid
from .benchmark import DATA, save
from .lean_benchmark import QS
from .lean_geometry import geometry_cost
from .lean_grid import Layout, LeanGrid, Sweep, balanced_grid, choose, fixed, score
from .wide_reference import OUTPUT, SIZES, read
from .wide_star import star_cost, walk_cost


def descendants(layout):
    """All nodes before the split root in the original postorder DAG."""
    root = hybrid.build(layout)
    total = 0
    for node, copies, _ in hybrid.tree(layout)[:-1]:
        call = hybrid.HybridCall(layout, node.call, root.unit)
        assert node.terminal
        total += copies*sum(reps*hybrid.fast(gate) for _, gate, reps in call.local())
    return total


def unpack(row):
    """Rebuild the actual recorded sweeps, including allocated hit banks."""
    sweeps = tuple(Sweep(*(int(row[f"{key}{i}"]) for key in ("q", "cells", "ticks")))
                   for i in (1, 2))
    return LeanGrid(int(row["capacity"]), int(row["m"]), sweeps, int(row["ordering"]))


def evaluate(layout, outer, rest):
    parts = outer.parts(star_counter=star_cost)
    amount = sum(parts.values())
    u, v = outer.sweeps
    return dict(n=layout.n, capacity=outer.n, m=outer.m,
                schedule="balanced" if outer.ordering else "fixed",
                q1=u.q, cells1=u.cells, ticks1=u.ticks,
                q2=v.q, cells2=v.cells, ticks2=v.ticks, **parts,
                grid=amount, non_grid=rest, total=amount+rest)


def replay(row):
    n, m = int(row["n"]), int(row["m"])
    layout = Layout(n, m, tight=True)
    if row["schedule"] == "balanced":
        q = int(row["q1"])
        outer = balanced_grid(layout.capacity, m, (q,))
    else:
        sweeps = tuple(fixed(layout.capacity, m, int(row[f"q{i+1}"]), i)
                       for i in range(2))
        outer = LeanGrid(layout.capacity, m, sweeps)
    result = evaluate(layout, outer, descendants(layout))
    assert all(str(v) == row[key] for key, v in result.items() if key in row)
    return result


def candidates(n):
    if n <= 10000:
        return (4, 5, 6)
    if n <= 50000:
        return (5, 6, 7, 8, 10)
    if n <= 200000:
        return (6, 8, 10, 12, 14)
    return (8, 10, 12, 14, 16, 18, 20)


def search(layout, balanced):
    """Choose a block size before charging the small directory setup."""
    from math import sqrt
    n, m = layout.capacity, layout.m
    if n <= 10000:
        if balanced:
            return balanced_grid(n, m, QS)
        return LeanGrid(n, m, choose(n, m))
    g, c = hybrid.grid(n, m, hybrid.cost.ROOT).layout
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    unit = geometry_cost(n, k, d, b)+star_cost(n, k, d, b)
    slot = walk_cost(k, d, b)

    def amount(sweep):
        return score(n, c, sweep, unit, slot)

    if balanced:
        from .wide_clock import adaptive
        best = selected = None
        for j in (45, 50, 55, 60):
            q = round(j*sqrt(g.width)/100)
            clock = adaptive(n, m, q, n+1, richer=True, fast=True)
            if clock is None or 2*clock.cells > g.cells:
                continue
            half = Sweep(q, clock.cells, clock.pulses)
            fee = 2*amount(half)+clock.control
            if best is None or fee < best:
                best = fee
                selected = LeanGrid(n, m, (half, half), clock.control)
        return selected

    # Select q with cheap public column bounds. Then tighten that one
    # clock by integer packing wherever the existing DP is applicable.
    blocks = {2**p for p in range(3, k.bit_length())}
    blocks.update(round(j*sqrt(g.width)/100) for j in range(20, 86, 5))
    sweeps = []
    for side in (False, True):
        def cost(q):
            limit = relaxed(n, m, q, n+1, side)
            return amount(Sweep(q, limit.cells, limit.pulses)), q
        q = min(blocks, key=cost)
        sweeps.append(fixed(n, m, q, side))
    return LeanGrid(n, m, tuple(sweeps))


def compare(arg):
    n, prior = arg
    if prior:
        rows = [replay(prior)]
    else:
        rows = []
        for m in candidates(n):
            layout = Layout(n, m, tight=True)
            rows.append(evaluate(layout, search(layout, False), descendants(layout)))
        # Rebalance the best three fixed schedules at this n.
        for row in sorted(rows, key=lambda r: r["total"])[:3]:
            layout = Layout(n, row["m"], tight=True)
            balanced = search(layout, True)
            if balanced:
                rows.append(evaluate(layout, balanced, row["non_grid"]))
    best = min(rows, key=lambda r: r["total"])
    print(n, best["m"], best["schedule"], best["total"], flush=True)
    return rows


def run(sizes, jobs, output):
    prior = read(DATA/"qft_lean"/"comparison.csv")
    args = [(n, prior.get(n)) for n in sizes]
    if jobs == 1:
        sets = list(map(compare, args))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            sets = list(pool.map(compare, args))
    output.mkdir(parents=True, exist_ok=True)
    save(output/"layouts.csv", [row for rows in sets for row in rows])
    save(output/"gates.csv", [min(rows, key=lambda row: row["total"]) for rows in sets])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.sizes, args.jobs, args.output)
