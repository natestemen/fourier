"""Benchmark finite implementations of the paper DAG against unmodified RRZ."""
import argparse
import csv
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from ..qft_base import EPSILON
from ..qft_base_qualtran import estimate
from ..qft_interface import costs
from .benchmark import DATA, save
from .extend import LargeGrid
from .hybrid import Layout, build, price
from .paper_plan import PROOF_M

OUTPUT = DATA/"qft_hybrid"
SIZES = (100, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 7500, 8000, 8190, 8191,
         8192, 8193, 8500, 8900, 9000, 9400, 9500, 9700, 9800, 9900, 9950, 9984, 9990,
         9996, 9998, 9999, 10000)
SPLITS = (*range(2, 11), 12, 16)


def reference(n):
    # The fixed-size comparison invokes unmodified snqft.costs.estimate
    # and checks the reference against its original Qualtran gate vector.
    row, _ = estimate(n, EPSILON)
    return dict(n=n, rrz_class=row["rrz_class"], rrz_qubits=row["rrz_qubits"],
                direct_class=row["with_one_line"]+sum(costs(n)))


def read_refs(path):
    with path.open(newline="") as f:
        return {int(r["n"]): {k: int(v) for k, v in r.items()} for r in csv.DictReader(f)}


def candidates(n):
    yield "base", Layout(n, PROOF_M, repeat=True)
    yield "uniform", Layout(n, 256, repeat=True)
    for m in SPLITS:
        if m > n:
            continue
        yield "one", Layout(n, m)
        yield "one_tight", Layout(n, m, tight=True)
        for inner in (2, 3, 4):
            for target in (4, 8, 16):
                if target >= (n+m-1)//m:
                    continue
                yield "full", Layout(n, m, inner, target)
                yield "full_tight", Layout(n, m, inner, target, tight=True)
                yield "expanded", Layout(n, m, inner, target, tight=True, adjacent=True)


def search(ref):
    n = ref["n"]
    best, counts = {}, Counter()
    for key, layout in candidates(n):
        row = price(layout)
        if key in ("full", "full_tight", "expanded"):
            if row["depth"] < 3 or not all(row[k] for k in ("P_split", "G_split", "B_split")):
                continue
        counts[key] += 1
        if key not in best or row["total_class"] < best[key]["total_class"]:
            best[key] = row
    for key, row in best.items():
        total, rrz = row["total_class"], ref["rrz_class"]
        yield dict(family=key, **row, trials=counts[key], rrz_class=rrz,
                   ratio=total/rrz, cut_needed=max(0, 1-rrz/total))


def layout_from(row):
    return Layout(*(int(row[k]) for k in ("n", "m", "inner", "exchange")),
                  *(str(row[k]) == "True" for k in ("tight", "repeat", "adjacent")))


def targets(ref, output):
    """Split-by-split break-even arithmetic and two controls at the top of the range."""
    n, rrz = ref["n"], ref["rrz_class"]
    rows = []
    for m in (*range(2, 17), 20, 24, 32):
        row = price(Layout(n, m, tight=True))
        gross, outer = row["total_class"], row["outer"]
        rest = gross-outer
        rows.append(dict(**row, rrz_class=rrz, non_grid=rest,
                         grid_budget=max(0, rrz-rest),
                         grid_speedup=outer/(rrz-rest) if rest < rrz else "",
                         half_grid_ratio=(outer+2*rest)/(2*rrz),
                         third_grid_ratio=(outer+3*rest)/(3*rrz)))
    save(output/"targets.csv", rows)
    fees = []
    for m in range(2, 7):
        root = build(Layout(n, m, tight=True))
        grid = next(gate for _, gate, _ in root.local() if isinstance(gate, LargeGrid))
        breakdown = {**grid.breakdown(), **grid.allowances()}
        assert sum(breakdown.values()) == rows[m-2]["outer"]
        fees.append(dict(n=n, m=m, ticks=grid.grid_info["ticks"], **breakdown))
    save(output/"grid.csv", fees)
    # Probe a uniform M with literal floor division on unpadded n, and
    # the small exchange bases otherwise excluded by the >=4 block screen.
    other = []
    for m in (4, 8, 12, 16, 24, 32, 48, 64, 80, 90, 96, 99, 100, 101, 102,
              104, 108, 112, 120, 128, 160, 192, 256):
        row = price(Layout(n, m, repeat=True))
        other.append(dict(**row, rrz_class=rrz, ratio=row["total_class"]/rrz))
    for m in range(2, 17):
        for target in (1, 2, 3, 4, 8, 16):
            row = price(Layout(n, m, 2, target))
            other.append(dict(**row, rrz_class=rrz, ratio=row["total_class"]/rrz))
    save(output/"sensitivity.csv", other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--refs", type=Path, help="Use cached direct and RRZ counts")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Expand each winning Qualtran graph")
    args = parser.parse_args()
    if version("qualtran") != "0.7.0" or version("snqft-resources") != "1.0.0":
        raise RuntimeError("use the pinned RRZ v1.0.0 environment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lookup = read_refs(args.refs) if args.refs else {}
    refs, rows = [], []
    for n in sorted(set(args.sizes)):
        ref = lookup[n] if n in lookup else reference(n)
        refs.append(ref)
        winners = list(search(ref))
        if args.verify:
            for row in winners:
                assert price(layout_from(row), verify=True)["total_class"] == row["total_class"]
        rows.extend(winners)
        print(n, {r["family"]: round(r["ratio"], 3) for r in winners}, flush=True)
        save(args.output_dir/"reference.csv", refs)
        save(args.output_dir/"comparison.csv", rows)
        if n == 9999:
            targets(ref, args.output_dir)


if __name__ == "__main__":
    main()
