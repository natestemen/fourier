import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import cossin
from scipy.stats import ortho_group
from yungdiagram import YoungDiagram

from experiments.ulv_circuit import factorization_error, replay, ulv_factor
from fourier.amatrix import a_matrix, staircase_a_matrix
from fourier.decompositions import (
    cs_butterfly,
    cs_factor,
    givens_factor,
    givens_reconstruct,
    parallel_depth,
    wei_di_fit,
)


@pytest.mark.parametrize("p", [[2, 1], [3, 2, 1], [4, 3, 2, 1], [6, 4, 2, 1]])
def test_givens_roundtrip_amatrix(p):
    A = a_matrix(YoungDiagram(p))
    gates, signs = givens_factor(A)
    k = A.shape[0]
    assert len(gates) <= k * (k - 1) // 2
    assert np.allclose(givens_reconstruct(k, gates, signs), A, atol=1e-10)


@pytest.mark.parametrize("k", [3, 5, 8])
def test_givens_roundtrip_random_orthogonal(k):
    A = ortho_group.rvs(k, random_state=np.random.default_rng(k))
    gates, signs = givens_factor(A)
    assert np.allclose(givens_reconstruct(k, gates, signs), A, atol=1e-10)


@pytest.mark.parametrize("p", [[3, 2, 1], [4, 3, 2, 1], [5, 4, 3, 2, 1]])
def test_cs_roundtrip(p):
    A = a_matrix(YoungDiagram(p))
    cs = cs_factor(A)
    assert np.allclose(cs.matrix(), A, atol=1e-12)
    assert cs.p + cs.q == A.shape[0]


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 8, 16])
def test_cs_butterfly_roundtrip(k):
    A = ortho_group.rvs(k, random_state=np.random.default_rng(k + 100))
    gates, signs = cs_butterfly(A)
    assert np.allclose(givens_reconstruct(k, gates, signs), A, atol=1e-9)


def test_cs_butterfly_depth_beats_givens():
    """The butterfly's disjoint CS layers roughly halve the dependency depth
    (≈ k vs ≈ 2k for column-major Givens)."""
    k = 16
    A = ortho_group.rvs(k, random_state=np.random.default_rng(0))
    g_givens, _ = givens_factor(A)
    g_cs, _ = cs_butterfly(A)
    assert parallel_depth(g_cs) <= k
    assert parallel_depth(g_givens) >= 2 * k - 4


def test_wei_di_reproduces_amatrix():
    """Fit the 4-addable staircase using 3 CNOT and 6 Ry gates."""
    A = a_matrix(YoungDiagram([3, 2, 1]))
    wd = wei_di_fit(A, restarts=10, seed=1)
    assert wd.det_fix  # det = −1
    assert wd.n_cnots == 3
    assert wd.residual < 1e-12
    assert np.allclose(wd.matrix(), A, atol=1e-6)


def test_wei_di_so4_needs_two_cnots():
    X = ortho_group.rvs(4, random_state=np.random.default_rng(7))
    if np.linalg.det(X) < 0:
        X[0] *= -1
    wd = wei_di_fit(X, restarts=10, seed=2)
    assert not wd.det_fix
    assert wd.n_cnots == 2
    assert wd.residual < 1e-12


def test_staircase_cs_blocks_fail_amatrix_content_test():
    """The eight-addable staircase obstructs recursion into smaller A-matrices."""
    def has_rank_one_differences(matrix):
        # Try each possible constant column. For a genuine A-matrix the
        # row differences of A[:,0] / A[:,j] are proportional across j.
        for j, column in enumerate(matrix.T):
            if not (np.all(column > 0) or np.all(column < 0)):
                continue
            ratios = column[:, None] / np.delete(matrix, j, axis=1)
            if np.linalg.matrix_rank(ratios[1:] - ratios[0], tol=1e-8) == 1:
                return True
        return False

    assert has_rank_one_differences(staircase_a_matrix(4))
    left, _, right_t = cossin(staircase_a_matrix(8), p=4, q=4, separate=True)
    for block in (*left, right_t[0].T, right_t[1].T):
        assert not has_rank_one_differences(block)


def test_ulv_staircase_reduces_rotation_count_with_small_error():
    k = 128
    ops, final, count, ranks = ulv_factor(staircase_a_matrix(k), b=32, delta=1e-4)
    assert ranks
    assert count == sum(op[0] in ("L", "R") for op in ops)
    assert count < k * (k - 1) // 2
    assert factorization_error(final) < 2e-4


def test_ulv_replay_preserves_saved_inputs_and_counts(capsys, tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "data" / "ulv_scaling.csv"
    original = path.read_bytes()
    rows = [row for row in csv.DictReader(original.decode().splitlines()) if row["k"] == "96"]
    monkeypatch.chdir(tmp_path)
    replay("scaling", [96])
    lines = capsys.readouterr().out.splitlines()
    assert rows and path.read_bytes() == original
    for line, row in zip(lines, rows, strict=True):
        assert f"profile={row['profile']} seed={row['seed']} " in line
        assert f"(saved {row['rotations']})" in line
        assert f"(saved {float(row['error']):.5g})" in line
    with pytest.raises(ValueError, match="No scaling rows"):
        replay("scaling", [1])
