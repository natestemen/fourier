"""Compute peak estimates for the exact gate-selected layouts in gates.csv."""
import argparse
from pathlib import Path

from .benchmark import save
from .wide_benchmark import unpack
from .wide_reference import OUTPUT, read
from .wide_space import estimate


def combine(folder):
    winners = read(folder/"gates.csv")
    reference = read(folder/"reference.csv")
    rows = []
    for n, row in winners.items():
        outer = unpack(row)
        space = estimate(outer)
        ref = reference[n]
        ours, rrz = int(row["total"]), int(ref["rrz"])
        qubits = int(ref["rrz_qubits"])
        rows.append(dict(n=n, m=outer.m, schedule=row["schedule"],
                         our_toffoli_class=ours, rrz_toffoli_class=rrz,
                         our_qubits=space["qubits"], rrz_qubits=qubits,
                         gate_ratio=ours/rrz, qubit_ratio=space["qubits"]/qubits,
                         **{k: v for k, v in space.items() if k != "qubits"}))
        if n in (100, 1000, 7500, 9999, 10000, 100000, 1000000):
            print(n, space["peak_stage"], ours, rrz, space["qubits"], qubits, flush=True)
    save(folder/"comparison.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    combine(parser.parse_args().folder)
