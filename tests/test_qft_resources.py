"""Check the two direct schedules and reproducibility of the degree sweep."""
import csv
from fractions import Fraction
from pathlib import Path

import pytest

from experiments.axial_lookup import reprice
from experiments.direct_clifford_cost import direct_cost, direct_widths
from experiments.direct_kernels import CX_PER_CCX, cordic, rotations
from experiments.direct_overhead import overhead
from experiments.direct_workspace import emit_factor
from experiments.normalized_angles import normalized_word
from experiments.qft_resources import resource_row
from experiments.reversible_gate_ir import BooleanBuilder, Circuit


def test_sweep_and_sample_reproduction():
    with (Path(__file__).parents[1] / "data/qft_resources.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["n"]) for r in rows[:10000]] == list(range(1, 10001))
    assert rows[-1]["n"] == "1000000"
    for row in rows:
        assert row["epsilon"] == "1/1000000"
        for prefix in ("", "stream_"):
            assert 0 < int(row[prefix+"qubits_reserved"]) <= int(row[prefix+"qubits_upper"])
            for measure in ("toffoli", "cnot"):
                assert 0 <= int(row[prefix+measure+"_counted"]) <= int(row[prefix+measure+"_upper"])
            for suffix in ("_counted", "_upper"):
                assert CX_PER_CCX*int(row[prefix+"toffoli"+suffix]) <= int(row[prefix+"cnot"+suffix])
        if row["n"] != "1":
            assert int(row["stream_qubits_upper"]) < int(row["qubits_upper"])
            assert int(row["stream_cnot_upper"]) > int(row["cnot_upper"])
    for n in [1, 3, 10, 100, 1000, 10000]:
        assert rows[n-1] == {k: str(v) for k, v in resource_row(n).items()}


@pytest.mark.parametrize("tables", [True, False])
def test_bookkeeping_difference_and_prior_all_gate_allowance(tables):
    n, eps = 18, Fraction(1, 1000)
    row = resource_row(n, eps, tables=tables)
    p, b = direct_widths(n, eps)
    core = reprice(direct_cost(n, eps, normalize=True), n.bit_length()+2, tables=tables)
    rot = rotations(n, p, b, eps, tables=tables)
    rest = overhead(n, p, b, axial=tables)
    assert row["axial_table"] == tables
    assert (p, b, rot.young_calls) == (core.angle_bits, core.weight_bits, core.generator_calls)
    for prefix in ("", "stream_"):
        assert (row[prefix+"toffoli_upper"]-row[prefix+"toffoli_counted"]
                == rest.bookkeeping.ccx)
        assert (row[prefix+"cnot_upper"]-row[prefix+"cnot_counted"]
                == rest.bookkeeping.cx+CX_PER_CCX*rest.bookkeeping.ccx)
    assert row["toffoli_upper"] == rot.ccx+rest.ccx
    assert row["cnot_upper"] == rot.cx+rest.cx+CX_PER_CCX*row["toffoli_upper"]
    assert row["cnot_upper"]+(15-CX_PER_CCX)*row["toffoli_upper"] <= core.total


def test_streaming_increment_matches_emitted_leaf_and_angle():
    # S2 has a single stage with K=4. Every padded leaf takes three
    # factors and every internal node needs one CORDIC. The *extra*
    # circuit is a forward tape, two copies and its physical inverse.
    n, eps = 2, Fraction(1, 2)
    row = resource_row(n, eps)
    p, b = direct_widths(n, eps)
    s, u, k = 4, b+3, 4
    c = Circuit()
    value = c.allocate(b+1)
    corner = c.allocate(s)
    for _ in range(k-1):
        value = emit_factor(c, value, corner, c.allocate(s), c.allocate(s),
                            c.allocate(3), left=True)
    a = Circuit()
    normalized_word(BooleanBuilder(a), a.allocate(u), a.allocate(u), p)
    assert a.gate_counts["ccx"] == cordic(u, p).ccx
    ccx = 2*(k*c.gate_counts["ccx"]+(k-1)*a.gate_counts["ccx"])
    cx = 2*(k*(c.gate_counts["cx"]+b+1)+(k-1)*(a.gate_counts["cx"]+p+1))
    assert row["stream_toffoli_upper"]-row["toffoli_upper"] == ccx
    assert row["stream_cnot_upper"]-row["cnot_upper"] == cx+CX_PER_CCX*ccx


@pytest.mark.parametrize("args", [(0,), (True,), (2, 0), (2, Fraction(51, 100))])
def test_parameters(args):
    with pytest.raises(ValueError):
        resource_row(*args)
