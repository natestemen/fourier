from collections import defaultdict

from experiments.qft_d5_compare import DATA, OLD, breakdown, comparison, read
from experiments.qft_recursive_cost import price
from experiments.qft_recursive_plan import Policy


def test_archived_totals_and_baselines():
    rows = read(DATA/"detail.csv")
    old = {(r["n"], r["family"]): r for r in read(OLD/"detail.csv")}
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["n"], row["family"]]
        assert row["kernel"] not in group
        group[row["kernel"]] = row
        assert row["synthesized"] == "1"
        assert int(row["toffoli_class"]) == sum(int(row[k]) for k in (
            "root", "inner_grid", "induction", "young", "controls", "ordinary",
            "active", "virtual", "index"))
    assert len(groups) == 178 and len(rows) == 890
    for r in read(DATA/"comparison.csv"):
        key = r["n"], r["family"]
        group = groups[key]
        assert set(group) == {"series", "d5", "series_short", "d5_short", "d5_atan"}
        for name, row in group.items():
            assert r[name+"_class"] == row["toffoli_class"]
            assert r[name+"_over_rrz"] == row["over_rrz"]
        if key in old:
            assert old[key]["toffoli_class"] == r["packed_class"]
            assert old[key]["trials"] == r["trials"]
            if r["family"] == "deep_fixed":
                assert r["series_class"] == old[r["n"], "series"]["toffoli_class"]
        else:
            assert int(r["n"]) > 10000 and not r["packed_class"]


def test_packed_screen_and_cells():
    previous = read(OLD/"detail.csv")+read(DATA/"large.csv")
    indexed = {(r["n"], r["family"]): r for r in previous}
    screens = read(DATA/"packed.csv")
    assert len(screens) == 18
    for r in screens:
        for family in ("single", "full", "full_ladder", "virtual_ladder"):
            ref = indexed[r["n"], family]
            assert ref["toffoli_class"] == r[family]
            assert ref["rrz_class"] == r["rrz_class"]
        assert int(r["optimistic_moments"]) > int(r["retained_table"])
        if int(r["n"]) < 10000:
            assert int(r["all_split_floor"]) > int(r["rrz_class"])
    for r in read(DATA/"cells.csv"):
        assert r == {k: str(v) for k, v in breakdown(int(r["n"])).items()}


def test_paired_9999_uses_one_policy():
    rows = [r for r in read(DATA/"detail.csv") if r["family"] == "full_ladder" and r["n"] == "9999"]
    for r in rows:
        p = Policy(*(int(r[k]) for k in ("f_split", "b_split", "f_base", "p_base",
                                         "g_base", "b_base", "inner_split", "plain_factor")),
                   adjacent_merges=r["adjacent_merges"] == "True")
        mode = True if r["kernel"] == "series" else r["kernel"]
        actual = price(9999, p, paper=mode)
        assert all(str(v) == r[k] for k, v in actual.items())
        r.update(actual)
        r["rrz_class"] = int(r["rrz_class"])
    rows.reverse()
    paired, = comparison(9999, rows, {})
    assert 1.053 < paired["paired_old_exp"] < 1.054
    assert 5000 < paired["paired_short_exp"] < 5002
