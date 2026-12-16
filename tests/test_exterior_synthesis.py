"""Physical, phase-sensitive checks of the optional grid backend."""

from math import pi
from pathlib import Path
import sys

import numpy as np
import pytest
import qiskit.synthesis
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from finite_gate_lowering import (  # noqa: E402
    FINITE_OPS, GridSynthesizer, SynthesisFailure, controlled_matrix, lower_circuit, ry_matrix,
)
from reversible_gate_ir import Circuit, inverse_gates  # noqa: E402


def _matrix(circuit, columns):
    result = np.zeros((1 << circuit.qubit_count, columns), dtype=complex)
    for j in range(columns):
        for i, z in circuit.simulate({j: 1}).items():
            result[i, j] = z
    return result


def test_grid_actual_two_qubit_words_meet_tolerance_and_cache_adjoints():
    backend = GridSynthesizer(1e-9)
    for angle in [pi / (1 << j) for j in range(15)] + [.5, 1.9123]:
        record = backend.synthesize(angle)
        assert set(record.gate_counts) <= FINITE_OPS - {"phase"}
        assert backend.synthesize(angle) is record
        circuit = Circuit()
        circuit.allocate(2)
        circuit.append(record.controlled_word)
        matrix = _matrix(circuit, 4)
        error = np.linalg.norm(matrix - controlled_matrix(ry_matrix(angle)), 2)
        assert error <= backend.tolerance
        assert error == pytest.approx(record.operator_error, abs=5e-14)
        np.testing.assert_allclose(matrix, record.full_matrix, rtol=0, atol=5e-14)
        negative = backend.synthesize(-angle)
        assert negative.controlled_word == inverse_gates(record.controlled_word)
        np.testing.assert_array_equal(negative.active_matrix, record.active_matrix.conj().T)


def test_exact_shortcuts_never_call_grid_search(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unnecessary grid search")

    monkeypatch.setattr(qiskit.synthesis, "gridsynth_rz", fail)
    backend = GridSynthesizer()
    for k in range(-8, 9):
        record = backend.synthesize(k*pi/2)
        assert record.recursion_degree == -1
        assert record.operator_error < 5e-15


def test_grid_rejects_a_bad_word_and_does_not_cache_it(monkeypatch):
    monkeypatch.setattr(qiskit.synthesis, "gridsynth_rz", lambda *a, **kw: QuantumCircuit(1))
    backend = GridSynthesizer()
    with pytest.raises(SynthesisFailure) as failure:
        backend.synthesize(-.5)
    assert failure.value.best.operator_error > .2
    assert not backend.records
    bad = QuantumCircuit(1)
    bad.rz(.25, 0)
    monkeypatch.setattr(qiskit.synthesis, "gridsynth_rz", lambda *a, **kw: bad)
    with pytest.raises(ValueError, match="unexpected grid"):
        backend.synthesize(.5)
    assert not backend.records


def test_grid_materialized_plan_restores_auxiliary_on_all_input_columns():
    circuit = Circuit()
    a, b = circuit.allocate(2)
    circuit.ry(pi/8, b)
    circuit.ry(-.5, a, control=b)
    circuit.ry(-pi/8, b)
    plan = lower_circuit(circuit, synthesizer=GridSynthesizer())
    actual = plan.materialize()
    assert actual.gate_counts == plan.gate_counts
    expected = np.vstack((_matrix(circuit, 4), np.zeros((4, 4))))
    assert np.linalg.norm(_matrix(actual, 4)-expected, 2) <= plan.operator_error_bound + 1e-13
    assert plan.operator_error_bound <= 3e-9
