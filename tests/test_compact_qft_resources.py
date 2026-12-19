"""Small compact encodings checked on the full padded space."""

import csv
from itertools import permutations
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest
from qiskit.quantum_info import Operator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from alternative_qft_probe import fourier_basis, representation, tableaux  # noqa: E402
from compact_qft_resources import (  # noqa: E402
    DEGREES, compile_compact_qft, embedded_reference, resource_row,
)


@pytest.mark.parametrize("degree", DEGREES)
def test_lexicographic_permutation_columns_and_padding(degree):
    target = embedded_reference(degree)
    size = factorial(degree)
    width = 1 << (size - 1).bit_length()
    expected = np.eye(width, dtype=complex)
    for j, g in enumerate(permutations(range(1, degree + 1))):
        for i, (shape, left, right) in enumerate(fourier_basis(degree)):
            basis = tableaux(shape)
            matrix = representation(shape, g)
            expected[i, j] = sqrt(len(basis) / size) * matrix[basis.index(left), basis.index(right)]
    np.testing.assert_allclose(target, expected, atol=1e-14, rtol=0)


def test_two_element_qft_is_hadamard():
    circuit = compile_compact_qft(2)
    assert circuit.count_ops() == {"h": 1}
    np.testing.assert_allclose(Operator(circuit).data, embedded_reference(2), atol=1e-14)


def test_verify_full_operators_and_compare_saved_resources():
    with (ROOT / "data/compact_qft_resources.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert [int(row["degree"]) for row in saved] == list(DEGREES)
    for n, fixture in zip(DEGREES, saved, strict=True):
        row = resource_row(n)
        assert row["operator_residual"] < 1e-8
        assert float(fixture["operator_residual"]) < 1e-8
        assert row["logical_qubits"] == int(fixture["logical_qubits"]) == (factorial(n)-1).bit_length()
        # Dense factorizations and optimization passes can differ across
        # numeric backends. Always verify the actual circuit and count gates.
        circuit = compile_compact_qft(n)
        assert circuit.num_ancillas == 0
        assert row["cx"] == circuit.count_ops().get("cx", 0)
        assert row["one_qubit_gates"] == circuit.size() - row["cx"]
        if n <= 2:
            assert row["cx"] == int(fixture["cx"]) == 0
        else:
            assert row["cx"] > 0 and int(fixture["cx"]) > 0


@pytest.mark.parametrize("degree", [0, 6, True, 2.5])
def test_dense_size_guard(degree):
    with pytest.raises(ValueError):
        embedded_reference(degree)
