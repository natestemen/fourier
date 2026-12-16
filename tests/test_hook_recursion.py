"""Compare the signed-word recursion with the independent group transform."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from hook_recursion import inverse_matrix, reseed, seed  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, tableaux  # noqa: E402


@pytest.mark.parametrize("n,a,b", [
    (3, 1, 0), (4, 0, 2), (5, 2, 0), (5, 1, 1), (5, 1, 2), (5, 2, 1),
])
def test_every_promised_fourier_column(n, a, b):
    basis = fourier_basis(n)
    selected = [i for i, (lam, _, _) in enumerate(basis)
                if len(lam) <= a or lam[a] <= b]
    actual = inverse_matrix([basis[i] for i in selected], a, b)
    np.testing.assert_allclose(actual, reference(n)[selected].T, atol=3e-14, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(selected)), atol=5e-14, rtol=0)


def test_two_independent_lr_copies_and_child_recovery():
    lam, mu = (3, 2, 1), (2, 1)
    ps = tableaux(lam)
    # With both child indices fixed, the residual vectors span both copies.
    i = tableaux(mu)[0]
    mat = np.array([[reseed(lam, p, 2, 1).get((mu, i, mu, i, t), 0.)
                     for t in ps] for p in ps])
    assert np.linalg.matrix_rank(mat, tol=1e-12) == 2
    basis = fourier_basis(6)
    selected = [k for k, (s, _, q) in enumerate(basis) if s == lam and q == ps[-1]]
    actual = inverse_matrix([basis[k] for k in selected], 2, 1)
    np.testing.assert_allclose(actual, reference(6)[selected].T, atol=3e-14, rtol=0)


def test_alternating_seed_and_rejected_shape():
    assert seed((3, 1, 1), 1, 1)[-1] == -1
    with pytest.raises(ValueError, match="outside"):
        seed((3, 2), 1, 1)
