"""Regression checks for archived sweep outputs and upstream denominators."""
import csv

from experiments.qft_recursive_cost import price
from experiments.qft_recursive_plan import Policy
from experiments.qft_recursive_sweep import DATA


def read(name):
    with (DATA/name).open(newline="") as f:
        return list(csv.DictReader(f))


def test_references_and_accounting():
    reference = {int(r["n"]): r for r in read("rrz.csv")}
    old = {int(r["n"]): r for r in read("../qft_optimized/base.csv")}
    assert len(reference) == 16
    for n in (100, 1000, 10000):
        for k in ("rrz_class", "rrz_qubits"):
            assert reference[n][k] == old[n][k]
    summary = {int(r["n"]): r for r in read("comparison.csv")}
    outer = {int(r["n"]): r for r in read("outer.csv")}
    assert reference.keys() == summary.keys() == outer.keys()
    seen = set()
    for row in read("detail.csv"):
        n, family = int(row["n"]), row["family"]
        assert (n, family) not in seen
        seen.add((n, family))
        assert row["rrz_class"] == reference[n]["rrz_class"] == summary[n]["rrz_class"]
        assert row["over_rrz"] == summary[n][family]
        assert float(row["over_rrz"]) == int(row["toffoli_class"])/int(row["rrz_class"])
        assert int(row["toffoli_class"]) == sum(int(row[key]) for key in
            ("root", "inner_grid", "induction", "young", "controls", "ordinary",
             "active", "virtual", "index"))
        assert row["synthesized"] == "1"
        if row["kernel"] == "packed":
            assert int(row["root"]) >= int(outer[n]["root"])
        assert summary[n]["free_descendants"] == outer[n]["over_rrz"]
        if family in ("full", "virtual", "full_ladder", "virtual_ladder"):
            assert int(row["F_split"]) > 1
            assert all(int(row[c+"_split"]) > 0 for c in "PGB")
        if family.startswith("virtual"):
            assert int(row["rectangles"]) > 0 and int(row["extremes"]) == 2*int(row["B_split"])
    assert len(seen) == 11*len(reference)


def test_reproduce_selected_full_rows():
    for row in read("detail.csv"):
        if (row["n"], row["family"]) not in {
                ("9999", "full_ladder"), ("9999", "virtual_ladder"),
                ("1000", "full"), ("100", "virtual"), ("100", "series")}:
            continue
        p = Policy(*(int(row[key]) for key in ("f_split", "b_split", "f_base", "p_base",
                                             "g_base", "b_base", "inner_split", "plain_factor")),
                   adjacent_merges=row["adjacent_merges"] == "True")
        result = price(int(row["n"]), p, paper=row["kernel"] == "series")
        for k, value in result.items():
            assert str(value) == row[k], (k, value, row[k])
