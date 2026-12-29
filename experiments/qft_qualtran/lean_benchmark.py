"""Grid-only changes relative to data/qft_hybrid. Use the pinned RRZ env."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

from .benchmark import DATA, save, upstream
from .hybrid_benchmark import read_refs
from .lean_grid import Layout, balanced_grid, price

OUTPUT = DATA/"qft_lean"
SIZES = (100, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 7500, 8000,
         8190, 8191, 8192, 8193, 8500, 8900, 9000, 9400, 9500, 9700, 9800,
         9900, 9950, 9984, 9990, 9996, 9998, 9999, 10000)
QS = (12, 16, 18, 20, 22, 23, 24, 26, 28, 30, 32)
CHECK = (8192, 9999)


def benchmark(ref):
    n, rrz = ref["n"], ref["rrz_class"]
    if n in CHECK:
        assert upstream(n)["toffoli_class"] == rrz
        assert upstream(n)["qubits"] == ref["rrz_qubits"]
    rows = []
    for m in (range(3, 9) if n == 9999 else (4, 5, 6)):
        size = Layout(n, m, tight=True).capacity
        balanced = balanced_grid(size, m, QS)
        for name, outer in (("fixed", None), ("balanced", balanced)):
            if name == "balanced" and not outer:
                continue
            row = price(n, m, outer=outer)
            rows.append(dict(schedule=name, **row, rrz=rrz, ratio=row["total"]/rrz,
                             headroom=rrz-row["total"], rrz_qubits=ref["rrz_qubits"]))
    best = min(rows, key=lambda r: r["total"])
    if n in CHECK:
        # Independently traverse the complete graphs at the chosen split.
        for name in ("fixed", "balanced"):
            m = best["m"]
            if not any(r["schedule"] == name and r["m"] == m for r in rows):
                continue
            outer = balanced_grid(best["capacity"], m, QS) if name == "balanced" else None
            price(n, m, outer=outer, verify=True)
    print(f'{n:>5}  {best["schedule"]:>8}  m={best["m"]}  '
          f'{best["speedup"]:.3f}x grid   {best["ratio"]:.4f} of RRZ', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    if version("qualtran") != "0.7.0" or version("snqft-resources") != "1.0.0":
        raise ValueError("run with Qualtran 0.7.0 and snqft-resources 1.0.0")
    refs = read_refs(DATA/"qft_hybrid"/"reference.csv")
    inputs = [refs[n] for n in sorted(set(args.sizes))]
    if args.jobs == 1:
        families = list(map(benchmark, inputs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            families = list(pool.map(benchmark, inputs))
    args.output.mkdir(exist_ok=True, parents=True)
    save(args.output/"layouts.csv", [r for group in families for r in group])
    save(args.output/"comparison.csv", [min(group, key=lambda r: r["total"]) for group in families])


if __name__ == "__main__":
    main()
