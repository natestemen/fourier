"""Compile and verify dense, minimum-width S_n Fourier circuits through n=5.

Inputs and outputs use compact integer ranks. The circuit is a small-instance
baseline and does not perform reversible ranking, unranking or gate rounding.
"""
from __future__ import annotations

import csv
from math import factorial
import sys

import numpy as np
import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.synthesis import qs_decomposition

from alternative_qft_probe import fourier_reference, permutation_from_word, transversal_words


SEED = 0
OPTIMIZATION_LEVEL = 3
DEGREES = range(1, 6)


def embedded_reference(degree: int) -> np.ndarray:
    """Map lexicographic permutation ranks to fourier_basis ranks, fixing padding."""
    if type(degree) is not int or degree not in DEGREES:
        raise ValueError("the dense baseline covers degrees 1 through 5")
    words = transversal_words(degree)
    order = sorted(range(len(words)), key=lambda i: permutation_from_word(words[i]))
    size = factorial(degree)
    qubits = (size - 1).bit_length()
    target = np.eye(1 << qubits, dtype=complex)
    target[:size, :size] = fourier_reference(degree)[:, order]
    return target


def _compile(target: np.ndarray) -> QuantumCircuit:
    if len(target) == 1:
        return QuantumCircuit(0)
    if len(target) == 2:
        circuit = QuantumCircuit(1)
        circuit.h(0)
        return circuit
    return transpile(qs_decomposition(target), basis_gates=["cx", "u"],
                     optimization_level=OPTIMIZATION_LEVEL, seed_transpiler=SEED)


def compile_compact_qft(degree: int) -> QuantumCircuit:
    """Return the explicit Qiskit circuit, with no auxiliary wires."""
    return _compile(embedded_reference(degree))


def resource_row(degree: int) -> dict:
    """Count operations and verify the complete padded operator up to global phase."""
    target = embedded_reference(degree)
    circuit = _compile(target)
    counts = circuit.count_ops()
    if (1 << circuit.num_qubits) != len(target) or set(counts) - {"cx", "u", "h"}:
        raise ValueError("unexpected circuit width or gate basis")
    actual = Operator(circuit).data
    phase = np.angle(np.vdot(target, actual))
    error = float(np.linalg.norm(actual * np.exp(-1j * phase) - target, 2))
    if not error < 1e-8:
        raise ArithmeticError(f"degree {degree} operator residual {error} failed the audit")
    return dict(degree=degree, logical_qubits=circuit.num_qubits, cx=counts.get("cx", 0),
                one_qubit_gates=counts.get("u", 0) + counts.get("h", 0),
                operator_residual=error, qiskit_version=qiskit.__version__,
                numpy_version=np.__version__, seed_transpiler=SEED,
                optimization_level=OPTIMIZATION_LEVEL)


if __name__ == "__main__":
    rows = [resource_row(degree) for degree in DEGREES]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
