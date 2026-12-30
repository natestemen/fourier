"""Cross-check both plotted series without the optional Qualtran environment."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/"data"
PARTS = ("commands", "routing", "hits", "geometry", "star", "walk", "endpoints",
         "positions", "strips", "transfer", "placements", "signed", "launches", "ordering")


def rows(path):
    with (DATA/path).open(newline="") as f:
        return list(csv.DictReader(f))


def test_full_range():
    ref = {r["n"]: r for r in rows("qft_wide/reference.csv")}
    gates = {r["n"]: r for r in rows("qft_wide/gates.csv")}
    chart = {r["n"]: r for r in rows("qft_wide/comparison.csv")}
    assert len(chart) == 78
    assert list(map(int, chart)) == sorted(map(int, chart))
    assert gates.keys() == ref.keys() == chart.keys()
    assert {"100", "1000", "10000", "100000", "1000000"} <= chart.keys()
    all_rows = rows("qft_wide/layouts.csv")
    for r in all_rows:
        assert int(r["total"]) == int(r["grid"])+int(r["non_grid"])
        assert int(r["grid"]) == sum(int(r[k]) for k in PARTS)
        assert int(r["capacity"]) == (int(r["n"])+int(r["m"])-1)//int(r["m"])*int(r["m"])
    for n, r in chart.items():
        assert gates[n] == min((v for v in all_rows if v["n"] == n), key=lambda v: int(v["total"]))
        assert r["our_toffoli_class"] == gates[n]["total"]
        assert r["schedule"] == gates[n]["schedule"] and r["m"] == gates[n]["m"]
        assert r["rrz_toffoli_class"] == ref[n]["rrz"]
        assert r["rrz_qubits"] == ref[n]["rrz_qubits"]
        peak = max(int(r[s+"_qubits"]) for s in ("boundary", "positions", "sweep", "extraction"))
        assert peak == int(r["our_qubits"]) == int(r[r["peak_stage"]+"_qubits"])
        assert peak >= int(r["resident_qubits"])+8*int(r["endpoint_floor"])
        assert float(r["gate_ratio"]) == int(gates[n]["total"])/int(ref[n]["rrz"])
        assert float(r["qubit_ratio"]) == peak/int(r["rrz_qubits"])
    assert min(int(n) for n, r in chart.items() if float(r["gate_ratio"]) < 1) == 7500
    assert 0.175 < float(chart["1000000"]["gate_ratio"]) < 0.177


def test_archive_preserved():
    wide = {r["n"]: r for r in rows("qft_wide/comparison.csv")}
    for r in rows("qft_lean/comparison.csv"):
        new = wide[r["n"]]
        assert r["rrz"] == new["rrz_toffoli_class"]
        assert r["rrz_qubits"] == new["rrz_qubits"]
        assert r["total"] == new["our_toffoli_class"]
        assert r["m"] == new["m"] and r["schedule"] == new["schedule"]
    for r in rows("qft_lean/audit.csv"):
        new = wide[r["n"]]
        if new["schedule"] == r["schedule"]:
            assert new["endpoint_floor"] == r["local_sort_qubits"]
