"""Pair fifth-power prices with the original series, packed and RRZ counts."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from . import qft_d5_cost as d5, qft_recursive_kernels as local
from .exterior_resources import precision
from .qft_recursive_plan import Policy, corner_cap, root10, tree
from .qft_recursive_cost import ROOT, digits, price
from .qft_recursive_grid import grid
from .qft_recursive_sweep import DATA as OLD, DEEP, SPLITS, candidates, write

DATA = OLD.parent/"qft_d5"
BACKENDS = (True, "d5", "series_short", "d5_short", "d5_atan")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def trials(n):
    for m in SPLITS:
        yield from candidates(n, m)
    if n <= 10000:
        for policy in (DEEP, Policy(3, 2, 64, 32, 16, 8, 2, 2), Policy(4, 8, 64, 64, 32, 8, 3, 2)):
            yield "deeper", policy
    yield "deep_fixed", DEEP


def search(n, rrz):
    """Same policies and precision for each backend, minimizing each independently."""
    best, counts = {}, Counter()
    for family, policy in trials(n):
        counts[family] += 1
        for mode in BACKENDS:
            total = price(n, policy, paper=mode, synthesize=False)["toffoli_class"]
            key = family, mode
            if key not in best or total < best[key][0]:
                best[key] = total, policy
    for (family, mode), (total, policy) in best.items():
        row = price(n, policy, paper=mode)
        assert total == row["toffoli_class"]
        yield dict(family=family, trials=counts[family], **row, rrz_class=rrz, over_rrz=total/rrz)


def comparison(n, rows, packed):
    groups = {}
    for r in rows:
        groups.setdefault(r["family"], {})[r["kernel"]] = r
    for family, group in groups.items():
        counts = {m: r["toffoli_class"] for m, r in group.items()}
        # Keep the input tree fixed for the paired contrasts, even when
        # a separately optimized row chooses a different branching factor.
        winner = group["d5_short"]
        p = Policy(**{key: winner[key] for key in Policy.__dataclass_fields__})
        paired = {name: price(n, p, paper=True if name == "series" else name,
                              synthesize=False)["toffoli_class"] for name in group}
        assert paired["d5_short"] == counts["d5_short"]
        if family == "deep_fixed" and packed:
            assert counts["series"] == int(packed["series"]["toffoli_class"])
        rrz = winner["rrz_class"]
        yield dict(n=n, family=family, trials=winner["trials"], rrz_class=rrz,
                   packed_class=int(packed[family]["toffoli_class"]) if packed else "",
                   packed_over_rrz=packed[family]["over_rrz"] if packed else "",
                   **{mode+"_class": amount for mode, amount in counts.items()},
                   **{mode+"_over_rrz": amount/rrz for mode, amount in counts.items()},
                   paired_old_exp=paired["series"]/paired["d5"],
                   paired_short_exp=paired["series_short"]/paired["d5_short"],
                   exp_change=paired["d5"]/paired["d5_short"],
                   atan_change=paired["d5_atan"]/paired["d5_short"])


def breakdown(n):
    """Matched cost of one open cell at the root of the archived fixed tree."""
    root = next(tree(n, DEEP))[0]
    k, d = corner_cap(n), (2*n+2).bit_length()
    tol = ROOT/(6*root.chunks*n+8*n+digits(root)+4*n*n.bit_length())
    spec = precision(k, d, tol)
    p = spec.order
    new = d5.components(k, d, tol, False, "d5_short", local.join)
    old_exp = d5.exp_legacy(k, p)
    old_box = local._moments(k, d, p)-old_exp
    w = spec.mass_bits+2*d+k.bit_length()+2
    old_read = (4*spec.rounds+2)*(d+2)*8*local.join(k*(d+2), w+4*d+16)
    before = local.kernel(k, d, tol, True).gates
    after = local.kernel(k, d, tol, "d5_short").gates
    assert before-old_box-old_read-old_exp == after-new.moments-new.reads-new.exponential
    return dict(n=n, D=2+n.bit_length()+10, k=k, d=d, order=p, angle_bits=spec.angle_bits,
                old_boxes=old_box, new_boxes=new.moments, box_ratio=old_box/new.moments,
                old_reads=old_read, new_reads=new.reads, read_ratio=old_read/new.reads,
                old_exp=old_exp, short_exp=new.exponential, rotation=new.rotations,
                other=after-new.rotations-new.exponential-new.moments-new.reads,
                old_cell=before, new_cell_unchanged_exp=after+old_exp-new.exponential,
                new_cell_short_exp=after, packed_local=local.finite_kernel(k, d, tol, False).gates)


def packed_screen(n, packed):
    """Can the new moments replace a log table in the retained packed grid?"""
    row = packed["full_ladder"]
    k, d = corner_cap(n), (2*n).bit_length()
    _, info = grid(n, int(row["chunks"]), ROOT)
    b, ticks = info["grid_bits"], info["ticks"]
    table = info["star"]//ticks
    # Generously waive exponentiation and conversion to base two. Even
    # understate the guard bits by using only the desired output width.
    logs = d5.moment_work(k, d, b, local.join)
    # Every split has at least n*m public ticks and b >= 16.
    floor = 2*n*d5.moment_work(k, d, 16, local.join)
    rrz = int(row["rrz_class"])
    return dict(n=n, rrz_class=rrz, full_ladder=int(row["toffoli_class"]),
                single=int(packed["single"]["toffoli_class"]),
                full=int(packed["full"]["toffoli_class"]),
                virtual_ladder=int(packed["virtual_ladder"]["toffoli_class"]),
                m=int(row["chunks"]), k=k, d=d, b=b, ticks=ticks,
                retained_table=table, optimistic_moments=logs,
                log_ratio=logs/table, all_split_floor=floor, floor_over_rrz=floor/rrz)


def large_controls(n, rrz):
    """Fixed follow-up at the two larger input sizes in the original RRZ grid."""
    m = next(int(r["chunks"]) for r in read(OLD.parent/"qft_optimized"/"grid.csv")
             if int(r["n"]) == n and r["policy"] == "retain")
    h = n//2
    high = 1 << (root10((2*n)**3*h**2)-1).bit_length()
    policies = {
        "single": Policy(m, 2, n-1, n, n, n),
        "full": Policy(m, h//4, (n-1)//m, h, h+1, 1, 2, 2),
        "full_ladder": Policy(m, h//4, (n-1)//m, h, h+1, 1, 2, 2, True),
        "virtual_ladder": Policy(m, h//high, (n-1)//m, h, h+1, 1, 2, 0, True),
    }
    for family, policy in policies.items():
        row = price(n, policy)
        yield dict(family=family, trials=1, **row, rrz_class=rrz, over_rrz=row["toffoli_class"]/rrz)


def benchmark(sizes, output):
    reference = {int(r["n"]): int(r["rrz_class"]) for r in read(OLD/"rrz.csv")}
    reference.update({int(r["n"]): int(r["rrz_class"])
                      for r in read(OLD.parent/"qft_optimized"/"base.csv") if int(r["n"]) > 10000})
    previous = read(OLD/"detail.csv")
    detail, summary, cells, screens, large = [], [], [], [], []
    for n in sizes or reference:
        packed = {r["family"]: r for r in previous if int(r["n"]) == n}
        rows = list(search(n, reference[n]))
        records = list(comparison(n, rows, packed))
        cells.append(breakdown(n))
        if not packed:
            packed = {row["family"]: row for row in large_controls(n, reference[n])}
            large.extend(packed.values())
        screens.append(packed_screen(n, packed))
        detail.extend(rows)
        summary.extend(records)
        selected = next(r for r in records if r["family"] == "full_ladder")
        print(n, "full_ladder vs RRZ", selected["d5_short_over_rrz"],
              "paired gain", selected["paired_short_exp"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write(output/"comparison.csv", summary)
    write(output/"detail.csv", detail)
    write(output/"cells.csv", cells)
    write(output/"packed.csv", screens)
    if large:
        write(output/"large.csv", large)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="*", type=int)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    benchmark(args.sizes, args.output_dir)
