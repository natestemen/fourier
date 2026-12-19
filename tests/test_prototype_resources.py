"""Compare the compressed count with the independent full compiler and audit."""

import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from finite_gate_lowering import lower_circuit  # noqa: E402
from full_qft_gate_probe import compile_full_qft  # noqa: E402
from prototype_resources import resource_rows  # noqa: E402


def _native(row):
    counts = {op: row[op] for op in ("cx", "cry", "ry", "phase", "x", "z")}
    counts["ccx"] = row["toffoli"]
    return {op: value for op, value in counts.items() if value}


def test_matches_emitted_circuits_across_word_widths():
    # Passing all three degrees at once exercises the incremental paths,
    # including rebuilding earlier boundaries at the wider global width.
    for row in resource_rows([1, 2, 4], fraction_bits=3, angle_bits=2):
        compiled = compile_full_qft(row["degree"], fraction_bits=3, angle_bits=2)
        assert _native(row) == compiled.circuit.gate_counts
        assert row["persistent_data_qubits"] == compiled.work_start
        assert row["shared_work_qubits"] == compiled.circuit.qubit_count - compiled.work_start
        assert row["logical_qubits"] == compiled.circuit.qubit_count + int(row["ry"] > 0)
        if row["degree"] <= 2:
            finite = lower_circuit(compiled.circuit, tolerance=3e-5, max_recursion_degree=5)
            assert row["logical_qubits"] == finite.qubit_count
            assert row["finite_cx"] == finite.gate_counts.get("cx", 0)


def test_matches_archived_s3_finite_audit():
    audit = json.loads((ROOT / "data/full_qft_gate_S3_b9_c9.json").read_text())["finite"]
    row, = resource_rows([3])
    for key in ("logical_qubits", "shared_work_qubits", "persistent_data_qubits"):
        assert row[key] == audit[key]
    assert _native(row) == audit["native_gate_counts"]
    assert row["finite_cx"] == audit["finite_gate_counts"]["cx"]


def test_saved_rows():
    with (ROOT / "data/prototype_resources.csv").open() as stream:
        rows = [{key: int(v) for key, v in row.items()} for row in csv.DictReader(stream)]
    assert [r["degree"] for r in rows] == list(range(1, 33))
    assert rows[:4] == resource_rows(range(1, 5))


@pytest.mark.parametrize("args", [([],), ([0],), ([1.5],), ([2], 1, 9), ([2], 9, 21)])
def test_rejects_invalid_parameters(args):
    with pytest.raises(ValueError):
        resource_rows(*args)
