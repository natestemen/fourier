"""Check archived integer sums, precision and reference values without Qualtran."""
import csv
from itertools import groupby
from math import log2
from pathlib import Path

from experiments.qft_qualtran.paper_plan import PROOF_M, call_bits

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def check(row):
    n, m, total = (int(row[k]) for k in ("n", "m", "total_class"))
    assert total == sum(int(row[k]) for k in ("ands", "cswap", "allowance_class"))
    groups = [op+boundary for op in "FPGB" for boundary in ("_split", "_base")]
    assert total == sum(int(row[k+"_class"]) for k in groups)
    calls = int(row["calls"])
    assert calls == sum(int(row[k+"_calls"]) for k in groups)
    assert 1 <= int(row["unique_calls"]) <= calls
    d = 12+n.bit_length()
    assert int(row["D"]) == d
    assert float(row["normalized"]) == total/(n**1.5*d**5)
    bits = int(row["call_bits"])
    if row["allocation"] == "operator":
        assert bits == 10+(calls-1).bit_length()
    else:
        assert bits == call_bits(n, calls, m)
    if m == PROOF_M:
        assert float(row["max_child_weight"]) <= 39/40
        assert (int(row["F_split_calls"]) == 0) == (n < m)


def test_paper_comparison():
    refs = {int(r["n"]): r["rrz_class"] for name in ("outer", "extended")
            for r in read(f"qft_qualtran/{name}.csv")}
    rows = read("qft_paper/comparison.csv")
    expected = set(refs) | {255, 256, 10**9, 10**10, 10**11, 10**12}
    assert {int(row["n"]) for row in rows} == expected
    for n, group in groupby(rows, lambda r: int(r["n"])):
        four = list(group)
        assert len(four) == 4
        assert {(int(r["m"]), r["allocation"]) for r in four} == {
            (m, a) for m in (256, PROOF_M) for a in ("operator", "paper")}
        assert len({r["rrz_class"] for r in four}) == 1
        for r in four:
            check(r)
            if n in refs:
                assert r["rrz_class"] == refs[n]
            assert float(r["over_rrz"]) == int(r["total_class"])/int(r["rrz_class"])
            if int(r["m"]) == PROOF_M:
                assert int(r["calls"]) == 1 and r["total_class"] == r["F_base_class"]
            elif n >= 256:
                assert int(r["f_depth"]) >= 2


def test_scaling():
    rows = read("qft_paper/scaling.csv")
    sizes = [int(r["n"]) for r in rows]
    assert sizes == sorted(set(sizes))
    assert sizes[-1] == 2**180 and PROOF_M-1 in sizes and PROOF_M**2-1 in sizes
    for r, n in zip(rows, sizes, strict=True):
        check(r)
        assert int(r["m"]) == PROOF_M and r["allocation"] == "paper"
        assert int(r["f_depth"]) == 1+(n >= PROOF_M)+(n >= PROOF_M**2)
    powers = {n.bit_length()-1: int(r["total_class"]) for n, r in zip(sizes, rows, strict=True)
              if n & (n-1) == 0}
    assert 1.5 < log2(powers[120]/powers[70])/50 < 1.6
    assert int(rows[-1]["extreme_ties"]) > 0
    assert int(rows[-1]["B_split_class"])*10 > 9*powers[180]
