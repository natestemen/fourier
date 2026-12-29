"""Reprice the complete recursion against unmodified RRZ at 1e-3 operator error."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

from . import qft_grid as packed
from .qft_recursive_cost import ROOT, price
from .qft_recursive_grid import grid
from .qft_recursive_plan import Policy, ceil_div, corner_cap, root10

DATA = Path(__file__).resolve().parents[1]/"data"/"qft_recursive"
DEEP = Policy(4, 4, 64, 32, 3, 16)
SPLITS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16)


def outer_bound(n, m):
    """A floor on this packed estimator only. Valid for any q and moves >= 1."""
    k, d, s = corner_cap(n), (2*n).bit_length(), n.bit_length()+2
    ticks = sum(packed.sw.limits(n, m, k, 16, side).cells for side in (False, True))
    star = packed.tabs.star(n, k, d, 16, retain=True).toffoli
    f = packed.sw.dynamic_cost(n)
    window = packed.sw._window(n, k, d)[0]
    move = f.move-packed.sw._window(2*n, k, d)[0]+window
    route = 8*n*f.move+ticks*(f.cell+2*window+2*move)
    decoder = packed.decoder(n, 1, True)[0]
    return ticks*(star+decoder)+route//15


def best_outer(n):
    """Minimize the root alone over every chunk count, pruning by outer_bound."""
    best = None
    evaluated = 0
    for m in range(2, n+1):
        if best is not None and outer_bound(n, m) >= best[0]:
            continue
        fee, info = grid(n, m, ROOT)
        if best is None or fee.gates < best[0]:
            best = fee.gates, m, info
        evaluated += 1
    return dict(n=n, evaluated=evaluated, root=best[0], chunks=best[1], **best[2])


def candidates(n, m):
    """Distinct top-level and internal branching. Always require a real root."""
    w = ceil_div(n, m)
    h = ceil_div(n, 2)
    flat = Policy(m, 2, n-1, n, n, n)
    yield "single", flat
    # Include P/G with direct exchanges, and both choices of which calls stop.
    one = replace(flat, p_base=h, g_base=h+1)
    yield "gather", one
    yield "gather", replace(one, p_base=max(2, h//4), g_base=max(3, h//4))
    # Force all 8m full-width chunk calls into a second grid.
    for inner in (2, 3, 4, 6):
        if inner > w:
            continue
        two = replace(flat, f_base=w-1, inner_split=inner)
        yield "nested", two
        yield "nested", replace(two, p_base=h, g_base=h+1)
        both = replace(one, f_base=w-1, inner_split=inner, b_base=1)
        # Require nontrivial bands (width >= 4) for strip recursion.
        # Also keep the literal two exceptional groups as a separate family.
        z = root10((2*n)**3*h**2)
        high = 1 << (z-1).bit_length()
        for split in sorted({2, 4, 8, h//high}):
            if split >= 2 and h//split >= high:
                yield "virtual", replace(both, b_split=split)
                yield "virtual_ladder", replace(both, b_split=split, adjacent_merges=True)
        for split in sorted({2, 4, 16, h//32, h//8, h//4}):
            if 2 <= split <= h//4:
                yield "full", replace(both, b_split=split, plain_factor=2)
                yield "full_ladder", replace(both, b_split=split, plain_factor=2, adjacent_merges=True)
    for split in sorted({2, 4, 16, h//32, h//8, h//4}):
        if 2 <= split <= h//4:
            yield "exchange", replace(one, b_split=split, b_base=1, plain_factor=2)


def search(n, rrz):
    winners, trials = {}, {}
    for m in SPLITS:
        for name, policy in candidates(n, m):
            row = price(n, policy, synthesize=False)
            mode = name.removesuffix("_ladder")
            assert mode not in ("nested", "full", "virtual") or row["F_split"] > 1
            assert mode not in ("exchange", "full", "virtual") or row["B_split"] > 0
            assert mode != "virtual" or row["extremes"] >= 2*row["B_split"]
            trials[name] = trials.get(name, 0)+1
            if name not in winners or row["toffoli_class"] < winners[name][0]:
                winners[name] = row["toffoli_class"], policy
    # Additional recursion depths. These policies split P and G below the first level.
    for p in (DEEP, Policy(3, 2, 64, 32, 16, 8, 2, 2), Policy(4, 8, 64, 64, 32, 8, 3, 2)):
        row = price(n, p, synthesize=False)
        trials["deeper"] = trials.get("deeper", 0)+1
        if "deeper" not in winners or row["toffoli_class"] < winners["deeper"][0]:
            winners["deeper"] = row["toffoli_class"], p
    for name in ("deep_fixed", "series"):
        winners[name] = None, DEEP
        trials[name] = 1
    for name, (expected, policy) in winners.items():
        row = price(n, policy, paper=name == "series")
        total = row["toffoli_class"]
        assert expected is None or total == expected
        yield dict(family=name, trials=trials[name], **row, rrz_class=rrz, over_rrz=total/rrz)


def write(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def benchmark(sizes, output):
    with (DATA/"rrz.csv").open(newline="") as source:
        reference = {int(r["n"]): int(r["rrz_class"]) for r in csv.DictReader(source)}
    summary, detail, outer = [], [], []
    for n in sizes or reference:
        rrz = reference[n]
        roots = best_outer(n)
        outer.append(dict(**roots, rrz_class=rrz, over_rrz=roots["root"]/rrz))
        rows = list(search(n, rrz))
        detail.extend(rows)
        ratios = {row["family"]: row["over_rrz"] for row in rows}
        summary.append(dict(n=n, rrz_class=rrz, free_descendants=roots["root"]/rrz, **ratios))
        print(n, " ".join(f"{key}={v:.4g}" for key, v in ratios.items()), flush=True)
    output.mkdir(exist_ok=True, parents=True)
    write(output/"comparison.csv", summary)
    write(output/"detail.csv", detail)
    write(output/"outer.csv", outer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    benchmark(args.sizes, args.output_dir)
