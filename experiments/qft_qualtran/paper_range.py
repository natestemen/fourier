"""D^5 paper versus RRZ from 100 through 1M. No hybrid or fitted constants."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]/"data"
OUTPUT = DATA/"qft_paper"/"range.csv"


def factors(n):
    """Representative factors in the theorem at epsilon=10^-3."""
    d = 12+n.bit_length()
    return n**1.5*d**5, n*d**5


def rows():
    from .paper import root_call
    from .paper_benchmark import price
    from .paper_plan import PROOF_M
    from .paper_base_space import estimate

    with (DATA/"qft_wide"/"reference.csv").open(newline="") as f:
        refs = list(csv.DictReader(f))
    assert int(refs[0]["n"]) == 100 and int(refs[-1]["n"]) == 10**6
    fg, fq = factors(100)
    for r in refs:
        n = int(r["n"])
        root = root_call(n)
        assert n < PROOF_M and not root.node[0] and not root.node[2]
        gates = price(n)
        assert gates["F_base_calls"] == gates["calls"] == 1 and gates["allocation"] == "paper"
        g, q = factors(n)
        yield dict(n=n, D=gates["D"], call_bits=root.bits,
                   paper_gate_growth=g/fg, paper_qubit_growth=q/fq,
                   rrz_gate_growth=int(r["rrz"])/int(refs[0]["rrz"]),
                   rrz_qubit_growth=int(r["rrz_qubits"])/int(refs[0]["rrz_qubits"]),
                   base_toffoli=gates["total_class"], rrz_toffoli=int(r["rrz"]),
                   rrz_qubits=int(r["rrz_qubits"]), **estimate(root))


def generate():
    results = list(rows())
    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    generate()
