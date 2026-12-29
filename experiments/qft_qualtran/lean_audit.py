"""Replay selected full counts in Qualtran and archive exact clock witnesses."""
import argparse
import csv
from pathlib import Path

from .benchmark import qubits, save, upstream
from .hybrid import Layout
from .lean_benchmark import OUTPUT
from .lean_grid import LeanGrid, Transform, balanced_grid, choose, endpoints, price
from .resources import gates, toffoli_class
from .tight_clock import adaptive


def replay(folder, sizes):
    with (folder/"layouts.csv").open(newline="") as f:
        layouts = list(csv.DictReader(f))
    checks, witnesses = [], []
    for n in sizes:
        ref = upstream(n)
        for name in ("fixed", "balanced"):
            row = min((r for r in layouts if int(r["n"]) == n and r["schedule"] == name),
                      key=lambda r: int(r["total"]))
            m = int(row["m"])
            layout = Layout(n, m, tight=True)
            N = layout.capacity
            assert ref["toffoli_class"] == int(row["rrz"])
            if name == "fixed":
                outer = LeanGrid(N, m, choose(N, m))
            else:
                q = int(row["q1"])
                outer = balanced_grid(N, m, (q,))
                clock = adaptive(N, m, q, N+1, richer=True)
                for path, weight in zip(clock.paths, clock.weights, strict=True):
                    witnesses.append(dict(n=n, capacity=N, m=m, q=q, weight=weight,
                                          ratio=str(clock.ratio), pulses=clock.pulses,
                                          endpoints=" ".join(map(str, path))))
            result = price(n, m, outer=outer, verify=True)
            assert all(str(v) == row[k] for k, v in result.items() if k != "speedup")
            full = gates(Transform(layout, outer))
            # This single local retained tape suffices to demonstrate that
            # the time-space trade is large. It is not the peak workspace.
            gate = next(endpoints(N, result["vertex_bits"]//(2*N+1)))[0]
            extra = result["grid"]-result["star"]-result["walk"]
            checks.append(dict(n=n, schedule=name, m=m, toffoli=full.toffoli,
                               and_bloq=full.and_bloq, cswap=full.cswap, t=full.t,
                               rotation=full.rotation, total=toffoli_class(full),
                               local_sort_qubits=qubits(gate), rrz=ref["toffoli_class"],
                               doubled_other_grid=result["total"]+extra))
            print(n, name, m, toffoli_class(full), flush=True)
    save(folder/"audit.csv", checks)
    save(folder/"certificates.csv", witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--sizes", nargs="+", type=int, default=[7500, 8192, 9999])
    opts = parser.parse_args()
    replay(opts.folder, opts.sizes)
