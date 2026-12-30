"""RRZ v1 reference for both panels, including the original grid comparison."""
import argparse
import csv
from importlib.metadata import version
from pathlib import Path

from .benchmark import DATA, save, upstream
from .lean_benchmark import SIZES as ARCHIVED


OUTPUT = DATA/"qft_wide"
SMALL = (125, 150, 200, 250, 300, 400, 600, 750, 900, 1250, 1500, 1750, 2500, 3500)
LARGE = tuple(d*j for d in (1000, 10000)
              for j in (11, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100))
SIZES = tuple(sorted((*ARCHIVED, *SMALL, *LARGE)))


def read(path):
    with path.open(newline="") as f:
        return {int(r["n"]): r for r in csv.DictReader(f)}


def run(sizes, output):
    if version("qualtran") != "0.7.0" or version("snqft-resources") != "1.0.0":
        raise ValueError("use the pinned RRZ environment")
    known = read(DATA/"qft_lean"/"comparison.csv")
    rows = []
    for n in sizes:
        r = upstream(n)
        if n in known:
            assert (r["toffoli_class"], r["qubits"]) == (
                int(known[n]["rrz"]), int(known[n]["rrz_qubits"]))
        rows.append(dict(n=n, rrz=r["toffoli_class"], rrz_qubits=r["qubits"],
                         rrz_qubit_method=r["qubit_method"]))
        print(n, r["toffoli_class"], r["qubits"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save(output/"reference.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    run(args.sizes, args.output)
