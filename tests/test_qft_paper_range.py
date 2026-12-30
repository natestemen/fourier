"""Reconcile the figure with the manuscript graph and both archives."""
import csv
from pathlib import Path

from experiments.qft_qualtran.paper_plan import PROOF_M, call_bits
from experiments.qft_qualtran.paper_range import factors

DATA = Path(__file__).resolve().parents[1]/"data"


def read(path):
    with (DATA/path).open(newline="") as f:
        return list(csv.DictReader(f))


def test_range():
    samples = read("qft_paper/range.csv")
    reference = read("qft_wide/reference.csv")
    paper = {r["n"]: r for r in read("qft_paper/comparison.csv")
             if int(r["m"]) == PROOF_M and r["allocation"] == "paper"}
    assert len(reference) == len(samples) == 78
    assert (samples[0]["n"], samples[-1]["n"]) == ("100", "1000000")
    for r, ref in zip(samples, reference, strict=True):
        n = int(r["n"])
        assert n < PROOF_M and int(r["call_bits"]) == call_bits(n, 1, PROOF_M)
        assert int(r["D"]) == 12+n.bit_length()
        assert r["n"] == ref["n"] and r["rrz_toffoli"] == ref["rrz"]
        assert r["rrz_qubits"] == ref["rrz_qubits"]
        if r["n"] in paper:
            assert r["base_toffoli"] == paper[r["n"]]["total_class"]
        for i, metric in enumerate(("gate", "qubit")):
            assert float(r["paper_"+metric+"_growth"]) == factors(n)[i]/factors(100)[i]
            col = ("rrz", "rrz_qubits")[i]
            assert float(r["rrz_"+metric+"_growth"]) == int(ref[col])/int(reference[0][col])
        assert int(r["qubits"]) == max(int(r[k+"_qubits"]) for k in (
            "matching", "moments", "exponential", "launch"))
