"""Cross-check the hybrid schedule and archived results without Qualtran."""
import csv
from pathlib import Path

from experiments.qft_qualtran import paper_plan
from experiments.qft_qualtran.hybrid_plan import Layout, tree

DATA = Path(__file__).resolve().parents[1]/"data"


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def test_paper_schedule_preserved():
    for n, m in ((100, 256), (9999, 256), (160, 8), (1025, 16), (453, 4)):
        layout = Layout(n, m, repeat=True)
        order, counts, depth = paper_plan.plan(n, m)
        rows = tree(layout)
        assert [node.call for node, _, _ in rows] == order
        assert {node.call: count for node, count, _ in rows} == counts
        assert max(z for _, _, z in rows) == depth
        for node, _, _ in rows:
            children, switches, blocks, ex = paper_plan.expand(node.call, m)
            assert (node.children, node.switches, node.chunks) == (children, switches, blocks)
            if ex:
                assert ex.pieces == node.exchange.pieces


def test_components_and_references():
    refs = {r["n"]: r for r in read("qft_hybrid/reference.csv")}
    for r in read("qft_qualtran/outer.csv"):
        if int(r["n"]) <= 10000:
            assert refs[r["n"]]["rrz_class"] == r["rrz_class"]
    families = {"base", "uniform", "one", "one_tight", "full", "full_tight", "expanded"}
    rows = read("qft_hybrid/comparison.csv")
    assert len(rows) == len(refs)*len(families)
    assert {(r["family"], r["n"]) for r in rows} == {(f, n) for f in families for n in refs}
    for row in rows+read("qft_hybrid/sensitivity.csv"):
        total, rrz = int(row["total_class"]), int(row["rrz_class"])
        assert row["rrz_class"] == refs[row["n"]]["rrz_class"]
        assert total == sum(int(row[k]) for k in ("outer", "inner_grid", "induction", "controls",
                                                    "index", "young", "ordinary", "virtual"))
        assert int(row["induction"]) == sum(int(row["induction_"+k])
                                            for k in ("controls", "young", "growth"))
        assert float(row["ratio"]) == total/rrz
        if row.get("family") in ("full", "full_tight", "expanded"):
            assert int(row["depth"]) >= 3
            assert all(int(row[k]) > 0 for k in ("P_split", "G_split", "B_split"))
        if int(row["F_split"]) > 0:
            assert int(row["outer"]) > 0
        if row.get("family") == "base":
            assert row["F_split"] == "0" and row["depth"] == "1"
    best = min((r for r in rows if int(r["n"]) < 10000 and int(r["F_split"]) > 0),
               key=lambda r: float(r["ratio"]))
    assert (best["n"], best["family"], best["m"]) == ("9999", "one_tight", "3")


def test_break_even():
    target = {int(r["m"]): r for r in read("qft_hybrid/targets.csv")}
    for r in read("qft_hybrid/grid.csv"):
        total = sum(int(v) for key, v in r.items() if key not in ("m", "n", "ticks"))
        assert total == int(target[int(r["m"])]["outer"])
    for r in target.values():
        rest, outer, ref = (int(r[k]) for k in ("non_grid", "outer", "rrz_class"))
        assert rest+outer == int(r["total_class"])
        if rest < ref:
            assert float(r["grid_speedup"]) == outer/(ref-rest)
        else:
            assert r["grid_speedup"] == ""
        assert float(r["half_grid_ratio"]) == (outer+2*rest)/(2*ref)
        assert float(r["third_grid_ratio"]) == (outer+3*rest)/(3*ref)
    best = min((r for r in target.values() if r["grid_speedup"]), key=lambda r: float(r["grid_speedup"]))
    assert best["m"] == "5" and 2.7 < float(best["grid_speedup"]) < 2.8
