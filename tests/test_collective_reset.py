"""Rigorous identities in the note are checked here on small finite examples."""

import numpy as np
import pytest

from experiments.collective_reset import (
    _closed, _columns, _lengths, four_closed, prefix_action, reset_gains, signed_transpose,
)


@pytest.mark.parametrize("r", [2, 4, 8, 16])
def test_one_particle_amplification_with_complex_phases(r):
    rng = np.random.default_rng(31 + r)
    g, _ = np.linalg.qr(rng.normal(size=(r, r)) + 1j*rng.normal(size=(r, r)))
    t = int(np.ceil(np.sqrt(r)))
    scale = np.sqrt(r) * np.sin(np.pi / (4*t + 2))
    left = np.zeros((2, r, r, r), complex)
    right = np.zeros_like(left)
    for j in range(r):
        left[0, j, :, j] = 1 / np.sqrt(r)
        right[0, :, j, j] = g[:, j] * scale
        right[1, :, j, j] = g[:, j] * np.sqrt(1 - scale**2)
    left, right = left.reshape(-1, r), right.reshape(-1, r)
    result = right.copy()
    for _ in range(t):
        result -= 2 * left @ (left.conj().T @ result)
        result = 2 * right @ (right.conj().T @ result) - result
    np.testing.assert_allclose(result, left @ g, atol=3e-14, rtol=0)


@pytest.mark.parametrize("k", [4, 6])
def test_block_gains_on_tensor_cube(k):
    total, layers = reset_gains(k, 3)
    for actual, same_block in layers:
        assert np.linalg.eigvalsh(actual - same_block)[0] >= -3e-13
        assert np.linalg.eigvalsh(total - actual)[0] >= -3e-13
    fraction = (k//2 - 1) / (k - 1)
    mean, lower = np.mean(layers, axis=0)
    np.testing.assert_allclose(lower, fraction * total, atol=3e-13, rtol=0)
    assert np.linalg.eigvalsh(mean - lower)[-1] > 1  # nonconsecutive blocks


@pytest.mark.parametrize("r,s,v,h", [
    ((1,), (1,), (1,), (1,)),
    ((2, 1), (2, 1), (1,), (1,)),
    ((1,), (2,), (1,), (1, 1)),
    ((1,), (1,), (1, 1), (1, 1)),
    ((2, 1), (2, 1), (2, 1), (1, 2)),
    ((2, 1), (2, 1), (2, 1, 1), (1, 2, 1)),
    ((2, 1), (1, 1), (0, 2), (1, 0)),
])
def test_four_closed_calls_with_all_output_phases(r, s, v, h):
    actual, expected = four_closed(r, s, v, h)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
    np.testing.assert_allclose(actual.T @ actual, np.eye(actual.shape[1]), atol=2e-13)


@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (3, 2, 1), (3, 2, 2), (4, 2, 1, 1)])
def test_ferrers_phase(shape):
    v = _lengths(_columns(shape, shape[0]))
    _, _, matrix = _closed(v, shape)
    assert matrix.shape == (1, 1)
    phase = (-1)**sum(a * (a-1)//2 for a in v)
    np.testing.assert_allclose(matrix, [[phase]], atol=2e-14, rtol=0)


def test_residual_horizontal_chain_need_not_be_highest():
    masks, paths, matrix = _closed((1, 1), (1, 1))
    row = paths.index(((), (1,), (1, 1), (1,), ()))
    np.testing.assert_allclose(matrix[row, [masks.index(9), masks.index(6)]],
                               np.array([1, -1])/np.sqrt(2), atol=1e-14, rtol=0)


def test_two_tableaux_share_a_reset_record_and_the_same_continuation():
    # On the zero-spin-weight subspace of this twisted adjoint, E_13/sqrt(2)
    # is the map for the spin-one branch, annihilating the spin-zero branch.
    labels, raising = prefix_action(4, 2, 4, 0, 0, 2)
    h = ((), (3,), (3, 1))
    columns = [labels.index((((), (1,), middle, (2, 1), (3, 1)), h))
               for middle in ((1, 1), (2,))]
    branch = raising[:, columns] / np.sqrt(2)
    np.testing.assert_allclose(np.sum(branch**2, axis=0), [0.25, 0.75], atol=1e-14, rtol=0)
    assert np.linalg.matrix_rank(branch, tol=1e-13) == 1


@pytest.mark.parametrize("p,q,degree", [(2, 3, 2), (3, 3, 4), (4, 3, 5), (3, 4, 8)])
def test_signed_grid_transpose(p, q, degree):
    actual, expected = signed_transpose(p, q, degree)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("prefix,i,j", [(2, 0, 1), (3, 0, 2), (3, 1, 2)])
def test_signed_prefix_action_does_not_depend_on_suffix(axis, prefix, i, j):
    # Compare with all smaller degrees on the prefix. Repeated copies must
    # have identical matrix elements, including signs in the V convention.
    p, q = (4, 3) if axis == 0 else (3, 4)
    labels, action = prefix_action(p, q, 4, axis, i, j)
    a, b = (prefix, q) if axis == 0 else (p, prefix)
    reference = {}
    for degree in range(5):
        cuts, mat = prefix_action(a, b, degree, axis, i, j)
        for row, dest in enumerate(cuts):
            for col, src in enumerate(cuts):
                if dest[1-axis] == src[1-axis]:
                    key = dest[axis], src[axis]
                    value = reference.setdefault(key, mat[row, col])
                    assert abs(value - mat[row, col]) < 2e-13
    wanted = np.zeros_like(action)
    for row, dest in enumerate(labels):
        for col, src in enumerate(labels):
            if dest[1-axis] == src[1-axis] and dest[axis][prefix:] == src[axis][prefix:]:
                wanted[row, col] = reference[dest[axis][:prefix+1], src[axis][:prefix+1]]
    assert np.max(np.abs(wanted)) > 0.9
    np.testing.assert_allclose(action, wanted, atol=2e-13, rtol=0)
