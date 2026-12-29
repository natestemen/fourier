"""Reprice fixed packed layouts, including every nonterminal F descendant."""
import argparse
import csv
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from qualtran.resource_counting import QubitCount, get_cost_value

from ..qft_recursive_cost import ROOT, allocate, slots
from ..qft_recursive_plan import Policy, tree
from .boundary import SortedCopy
from .decoder import Decode
from .grid import OuterGrid, gates, logs, toffoli_class

DATA = Path(__file__).resolve().parents[2]/"data"
FAMILIES = ("single", "full_ladder", "full", "virtual_ladder")


def read(path):
    with (DATA/path).open() as f:
        yield from csv.DictReader(f)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def qubits(b):
    return int(get_cost_value(b, QubitCount()))


@lru_cache(maxsize=128)
def upstream(n):
    from snqft.costs import estimate
    return estimate(n, 1e-3)


def check_rrz(n, ref, gate):
    from snqft.costs import toffoli_class as reference
    assert upstream(n)["toffoli_class"] == ref
    assert reference(gates(gate)) == toffoli_class(gates(gate))


def outer_row(gate, ref, verify):
    n, s = gate.n, gate.n.bit_length()+2
    old, info = gate.prior
    if verify:
        check_rrz(n, ref, gate)
    _, tick, _ = gate.regions[0]
    sort = SortedCopy(1 << (8*n-1).bit_length(), 16*s)
    compact = SortedCopy(sort.size, sort.width, compact=True)
    sort_delta = 512*(toffoli_class(gates(compact))-toffoli_class(gates(sort)))
    b = tick.b
    gc = gates(gate)
    graph = toffoli_class(gc)
    total = gate.total()
    # Costs below use 4 T per AND, 7 per exact Fredkin/Toffoli, and
    # 2 per controlled H (two fixed rotations). No gate synthesis in class.
    assert gc.t == 0 and gc.measurement == gc.and_bloq
    return dict(n=n, chunks=gate.chunks, block=tick.q, moves=tick.moves,
                ticks=info["ticks"], grid_bits=b, **gate.breakdown(),
                ands=gc.and_bloq, cswap=gc.cswap, toffoli=gc.toffoli, t=gc.t,
                rotations=gc.rotation, measurements=gc.measurement, clifford=gc.clifford,
                graph_t_budget=4*gc.and_bloq+7*(gc.toffoli+gc.cswap)+gc.rotation+gc.t,
                graph_class=graph, **gate.allowances(), allowance_class=total-graph,
                prior_class=old.gates, total_class=total, rrz_class=ref, over_rrz=total/ref,
                star_qubits=qubits(logs(n, tick.k, b)),
                decode_qubits=qubits(Decode(s, n, n, tick.q, tick.moves)),
                directory_qubits=max(qubits(d) for d, _, _ in gate.regions),
                sort_qubits=qubits(sort), compact_sort_qubits=qubits(compact),
                compact_total_class=total+sort_delta)


def policy(row):
    fields = ("f_split", "b_split", "f_base", "p_base", "g_base", "b_base",
              "inner_split", "plain_factor")
    return Policy(*(int(row[key]) for key in fields), row["adjacent_merges"] == "True")


def recursive_row(row, verify):
    n, ref = int(row["n"]), int(row["rrz_class"])
    nodes = tuple(tree(n, policy(row)))
    unit = allocate(nodes)
    root = OuterGrid(n, nodes[0][0].chunks, ROOT)
    if verify:
        check_rrz(n, ref, root)
    assert root.prior[0].gates == int(row["root"])
    prior_inner = new_inner = calls = 0
    graph = toffoli_class(gates(root))
    for node, count in nodes[1:]:
        if node.call.op == "F" and not node.terminal:
            child = OuterGrid(node.call.b, node.chunks, slots(node)*unit)
            prior_inner += count*child.prior[0].gates
            new_inner += count*child.total()
            graph += count*toffoli_class(gates(child))
            calls += count
    assert prior_inner == int(row["inner_grid"])
    prior = int(row["toffoli_class"])
    rest = prior-int(row["root"])-prior_inner
    total = rest+root.total()+new_inner
    return dict(n=n, family=row["family"], chunks=root.chunks, inner_calls=calls,
                root=root.total(), inner_grid=new_inner, graph_class=graph,
                grid_allowance_class=total-rest-graph, unchanged_non_grid=rest,
                prior_class=prior, total_class=total, rrz_class=ref, over_rrz=total/ref)


def run(output, sizes=None, verify=False):
    if version("qualtran") != "0.7.0":
        raise ValueError("use Qualtran 0.7.0 as in RRZ v1.0.0")
    if verify and version("snqft-resources") != "1.0.0":
        raise ValueError("verification needs the unmodified RRZ v1.0.0 environment")
    archived = {int(r["n"]): r for r in read("qft_recursive/outer.csv")}
    policies = {}
    for path in ("qft_recursive/detail.csv", "qft_d5/large.csv"):
        for r in read(path):
            if r["family"] in FAMILIES:
                policies.setdefault(int(r["n"]), {})[r["family"]] = r
    requested = sorted(policies if not sizes else set(sizes))
    outer, detail = [], []
    for n in requested:
        print(f"Counting {n:,} boxes", flush=True)
        selected = policies[n]
        # Use the root-only policy where archived. The large follow-ups
        # have a fixed split shared with the single-grid policies.
        previous = archived.get(n, selected["single"])
        gate = OuterGrid(n, int(previous["chunks"]))
        assert gate.prior[0].gates == int(previous["root"])
        outer.append(outer_row(gate, int(previous["rrz_class"]), verify))
        detail.extend(recursive_row(selected[key], verify) for key in FAMILIES)
    output.mkdir(parents=True, exist_ok=True)
    save(output/"outer.csv", outer)
    save(output/"recursive.csv", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=DATA/"qft_qualtran")
    p.add_argument("--verify-rrz", action="store_true", help="rerun snqft v1.0.0 at each size")
    p.add_argument("--sizes", nargs="+", type=int, help="subset of the archived benchmark sizes")
    args = p.parse_args()
    run(args.output_dir, args.sizes, args.verify_rrz)
