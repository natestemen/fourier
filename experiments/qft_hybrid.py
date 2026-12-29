"""Price the Fourier recursion at finite capacities, with direct Young actions.

Each child independently chooses between induction and a further exchange
grid, including the coherently sized band calls. Costs are analytical.
"""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .qft_base import DATA, input_ands
from .qft_grid import EPS, child, gradient_counts, grid_row
from .qft_recursion import _schedule, allowance, child_epsilon


@dataclass(frozen=True)
class Plan:
    total: int
    t: int
    two_qubit: int
    bits: int
    depth: int
    grids: int
    layout: str


def direct(v, eta):
    cost = child(v, eta)
    return Plan(cost.total, 7*cost.total+2*cost.controlled_h,
                64*cost.total+cost.lookup_cx+cost.controlled_h, cost.bits, 0, 0, "direct")


def _adapt(plan, ccx):
    return Plan(plan.total+ccx, plan.t+7*ccx, plan.two_qubit+32*ccx,
                plan.bits, plan.depth, plan.grids, plan.layout)


def trial(n, m, retain, eps, depth, cutoff, fixed):
    """One candidate split. Gradient preparation is shared across the tree."""
    if depth < 1 or not 2 <= m <= n or cutoff < 2:
        raise ValueError("invalid tree")
    g, c = _schedule(n, m, eps)
    row = grid_row(n, m, retain, fixed, epsilon=eps)
    total, ts, cx = row["total_class"], row["t_budget"], row["two_qubit_budget"]
    q, moves = row["block"], row["moves"]
    layout = f"{m}x{q}x{moves}"
    bits = max(row["grid_bits"], row["child_bits"])
    levels = grids = 1
    if depth > 1:
        for i, v in enumerate((g.width, *g.band_caps)):
            if v < cutoff:
                continue
            sub_eps = child_epsilon(eps, v, c.child_steps)
            old = direct(v, 7*sub_eps/16)
            new = nested(v, retain, sub_eps, depth-1, cutoff)
            if new.total >= old.total:
                continue
            count = (8 if i == 0 else 4)*m
            total += count*(new.total-old.total)
            ts += count*(new.t-old.t)
            cx += count*(new.two_qubit-old.two_qubit)
            bits = max(bits, new.bits)
            grids += count*new.grids
            levels = max(levels, new.depth+1)
            layout += f" [{count}*F({v})={new.layout}]"
    return Plan(total, ts, cx, bits, levels, grids, layout)


@lru_cache(maxsize=256)
def nested(v, retain, eps, depth, cutoff):
    """Best tested nested layout, including the rank-to-permutation adapter."""
    # Keep the nested search small. The outer sweep prices every q, B.
    k = _schedule(v, 2, eps)[1].mode_cap
    fixed = (6, min(k, 64 if v <= 200_000 else 128))
    candidate = min((trial(v, m, retain, eps, depth, cutoff, fixed)
                     for m in (2, 4, 6, 8, 10) if m <= v), key=lambda p: p.total)
    s = v.bit_length()+2
    return _adapt(candidate, s*v*(16*v+1000))


def search(row, depth=3, cutoff=100_000):
    """Compare the direct root and the saved winner with recursive alternatives."""
    n, m = int(row["n"]), int(row["chunks"])
    retain = row["policy"] == "retain"
    fixed = int(row["moves"]), int(row["block"])
    base = _adapt(direct(n, 6*EPS/16), input_ands(n))
    flat = trial(n, m, retain, EPS, 1, cutoff, fixed)
    assert flat.total == int(row["total_class"])
    splits = {m}
    if depth > 1:
        splits.update(a for a in (2, 3, 4, 5, 6, 8, 10, 12, 16)
                      if a <= n and (n+a-1)//a >= cutoff)
    trials = [trial(n, a, retain, EPS, depth, cutoff, fixed) for a in sorted(splits)]
    grid = min(trials, key=lambda p: p.total)
    best = min(base, grid, key=lambda p: p.total)
    prep, cx = gradient_counts(best.bits, EPS)
    rrz = int(row["rrz_class"])
    deep = [p for p in trials if p.depth > 1]
    example = min(deep, key=lambda p: p.total) if deep else None
    return dict(n=n, policy=row["policy"], max_depth=depth, cutoff=cutoff,
                direct_class=base.total, flat_class=flat.total,
                recursive_trial=example.layout if example else "",
                recursive_trial_class=example.total if example else "",
                grid_layout=grid.layout, grid_class=grid.total, grid_depth=grid.depth,
                selected=best.layout, grids=best.grids, total_class=best.total,
                t_budget=best.t+prep.t_count, two_qubit_budget=best.two_qubit+cx,
                gradient_bits=best.bits+2, rrz_class=rrz, over_rrz=best.total/rrz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--cutoff", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    parser.add_argument("--grid", type=Path, default=DATA/"grid.csv")
    args = parser.parse_args()
    with args.grid.open(newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            r = search(row, args.depth, args.cutoff)
            print(r["n"], r["policy"], r["selected"], r["over_rrz"], flush=True)
            rows.append(r)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/"hybrid.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
