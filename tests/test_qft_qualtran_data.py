"""Check accounting and comparisons without an optional Qualtran installation."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/"data"


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def test_outer_accounting():
    upstream = {r["n"]: r["rrz_class"] for r in read("qft_recursive/rrz.csv")}
    upstream.update({r["n"]: r["rrz_class"] for r in read("qft_optimized/base.csv")})
    previous = {r["n"]: r for r in read("qft_recursive/outer.csv")}
    rows = read("qft_qualtran/outer.csv")
    assert len(rows) == len(upstream) == len({r["n"] for r in rows})
    for row in rows:
        n = row["n"]
        assert row["rrz_class"] == upstream[n]
        if n in previous:
            assert row["prior_class"] == previous[n]["root"]
            for key in ("chunks", "moves", "block", "ticks", "grid_bits"):
                assert row[key] == previous[n][key]
        r = {k: int(v) for k, v in row.items() if k != "over_rrz"}
        assert r["graph_class"] == sum(r[key] for key in (
            "directory", "decoder", "pending", "frontier", "star", "walk",
            "endpoints", "positions", "adapters"))
        assert r["allowance_class"] == sum(r[key] for key in (
            "strips", "indices", "placements", "transfer", "signed", "other_ct_class"))
        assert r["graph_class"] == r["ands"]+r["cswap"]+r["toffoli"]+r["t"]//4
        assert r["measurements"] == r["ands"]
        assert r["total_class"] == r["graph_class"]+r["allowance_class"]
        assert float(row["over_rrz"]) == r["total_class"]/r["rrz_class"]
        assert r["compact_total_class"] > r["total_class"]
        assert r["compact_sort_qubits"] < r["sort_qubits"]


def test_recursive_accounting():
    reference = {(r["n"], r["family"]): r for path in
                 ("qft_recursive/detail.csv", "qft_d5/large.csv") for r in read(path)}
    rows = read("qft_qualtran/recursive.csv")
    sizes = {r["n"] for r in read("qft_qualtran/outer.csv")}
    families = {"single", "full_ladder", "full", "virtual_ladder"}
    assert {(r["n"], r["family"]) for r in rows} == {(n, fam) for n in sizes for fam in families}
    assert len(rows) == len(sizes)*len(families)
    for row in rows:
        old = reference[row["n"], row["family"]]
        assert row["rrz_class"] == old["rrz_class"]
        assert row["prior_class"] == old["toffoli_class"]
        assert row["chunks"] == old["chunks"]
        assert (int(row["inner_calls"]) == 0) == (row["family"] == "single")
        rest = int(row["unchanged_non_grid"])
        assert rest == int(old["toffoli_class"])-int(old["root"])-int(old["inner_grid"])
        grids = int(row["root"])+int(row["inner_grid"])
        assert grids == int(row["graph_class"])+int(row["grid_allowance_class"])
        assert int(row["total_class"]) == grids+rest
        assert float(row["over_rrz"]) == int(row["total_class"])/int(row["rrz_class"])


def test_extended_curves():
    refs = {int(r["n"]): int(r["rrz_class"]) for r in read("qft_qualtran/outer.csv")}
    extended = read("qft_qualtran/extended.csv")
    sensitivity = read("qft_qualtran/sensitivity.csv")
    assert len(extended) == 21 and len(sensitivity) == 7
    for rows, chunks in [(extended, 10), (sensitivity, 20)]:
        sizes = [int(r["n"]) for r in rows]
        assert sizes == sorted(set(sizes)) and sizes[-1] == 100_000_000
        for row in rows:
            r = {k: int(v) for k, v in row.items() if not k.endswith("over_rrz")}
            if chunks == 10:
                assert r["n"] not in refs
                refs[r["n"]] = r["rrz_class"]
            assert r["rrz_class"] == refs[r["n"]]
            assert r["chunks"] == chunks and r["inner_calls"] == 8*chunks
            assert r["root"]+r["inner_grid"] == r["graph_class"]+r["grid_allowance_class"]
            assert r["total_class"] == r["root"]+r["inner_grid"]+r["unchanged_non_grid"]
            assert 0 < r["induction"] <= r["unchanged_non_grid"]
            assert float(row["outer_over_rrz"]) == r["root"]/r["rrz_class"]
            assert float(row["over_rrz"]) == r["total_class"]/r["rrz_class"]
    assert int(extended[-1]["total_class"]) > refs[100_000_000] > int(sensitivity[-1]["total_class"])
