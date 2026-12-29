"""Independent checks of the published rows without Qualtran or SciPy."""
import csv
from fractions import Fraction
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/"data"
PARTS = ("commands", "routing", "hits", "geometry", "star", "walk", "endpoints", "positions",
         "strips", "transfer", "placements", "signed", "launches", "ordering")


def read(name):
    with (DATA/name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_totals_and_benchmark():
    refs = {r["n"]: r for r in read("qft_hybrid/reference.csv")}
    targets = {r["m"]: r for r in read("qft_hybrid/targets.csv")}
    layouts = read("qft_lean/layouts.csv")
    winners = read("qft_lean/comparison.csv")
    assert len(winners) == len(refs)
    for row in layouts:
        ref = refs[row["n"]]
        assert row["rrz"] == ref["rrz_class"] and row["rrz_qubits"] == ref["rrz_qubits"]
        grid, rest, total, rrz = (int(row[k]) for k in ("grid", "non_grid", "total", "rrz"))
        assert grid == sum(int(row[k]) for k in PARTS)
        assert total == grid+rest
        assert rrz-total == int(row["headroom"])
        assert total/rrz == float(row["ratio"])
        assert int(row["old_grid"])/grid == float(row["speedup"])
        assert int(row["children"]) > 0 and int(row["capacity"]) >= int(row["n"])
        if row["n"] == "9999":
            old = targets[row["m"]]
            assert [row[k] for k in ("non_grid", "old_grid", "children")] == [
                old[k] for k in ("non_grid", "outer", "F_base")]
    for r in winners:
        assert r == min((x for x in layouts if x["n"] == r["n"]), key=lambda x: int(x["total"]))
    assert min(int(r["n"]) for r in winners if int(r["headroom"]) > 0) == 7500


def test_graph_checks():
    layouts = read("qft_lean/layouts.csv")
    for row in read("qft_lean/audit.csv"):
        old = next(r for r in layouts if all(r[k] == row[k] for k in ("schedule", "m", "n")))
        assert row["total"] == old["total"]
        assert sum(int(row[k]) for k in ("toffoli", "and_bloq", "cswap")) + int(row["t"])//4 == int(row["total"])
        other = int(old["grid"])-int(old["star"])-int(old["walk"])
        assert int(row["doubled_other_grid"]) == int(row["total"])+other
        if row["n"] == "9999" and row["schedule"] == "balanced":
            assert int(row["doubled_other_grid"]) < int(row["rrz"])


def test_archived_witnesses():
    witnesses = read("qft_lean/certificates.csv")
    for n in ("7500", "8192", "9999"):
        family = [r for r in witnesses if r["n"] == n]
        first = family[0]
        m, q = int(first["m"]), int(first["q"])
        w = int(first["capacity"])//m
        delta, weight = [0]*(w+1), 0
        for row in family:
            assert all(row[k] == first[k] for k in ("m", "q", "ratio", "pulses", "capacity"))
            path = list(map(int, row["endpoints"].split()))
            assert path[:2] == [0, 1] and path[-1] == w
            v = int(row["weight"])
            assert v > 0
            weight += v
            for p, end in zip(path, path[1:]):
                assert p < end <= max(1, 3*p)
                delta[p+1] += v*q*(p+end)
                if end-p > q:
                    delta[p+q+1] += v*2*w
        ratio = Fraction(first["ratio"])
        cost = 0
        for i in range(1, w+1):
            cost += delta[i]
            assert cost <= 2*q*weight*i*ratio
        assert int(first["pulses"]) == int(w*m*m*ratio+w)
