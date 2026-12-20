"""Local GT square-root transport and singular diagonal preconditioning.

Arrowheads include absent channels. The last tests use synthetic Hermitian
blocks, so both a kernel and well-separated diagonal scales can be imposed
without constructing an enormous tableau representation.
"""
from fractions import Fraction
from math import prod, sqrt

import numpy as np
import pytest


def arrow(alpha, eta):
    """Build the ordinary reduced CG arrowhead by its residues."""
    d = len(alpha)
    assert len(eta) == d-1
    assert all(alpha[i] >= y >= alpha[i+1] for i, y in enumerate(eta))
    b = [x-r for r, x in enumerate(alpha)]
    a = [x-r-1 for r, x in enumerate(eta)] + [sum(alpha)-sum(eta)]
    weights = [
        Fraction(-prod(z-y for y in b),
                 prod(z-y for j, y in enumerate(a[:-1]) if i != j))
        for i, z in enumerate(a[:-1])
    ]
    coupling = np.sqrt([float(v) for v in weights])
    matrix = np.diag(np.array(a, float))
    matrix[:-1, -1] = coupling
    matrix[-1, :-1] = coupling
    u = np.zeros((d, d))
    for r, x in enumerate(b):
        if x in a[:-1]:
            j = a[:-1].index(x)
            assert weights[j] == 0 and j == r-1
            u[r, j] = 1
        else:
            u[r, -1] = 1
            u[r, :-1] = coupling/np.array([x-y for y in a[:-1]])
            u[r] /= np.linalg.norm(u[r])
    return np.array(a), np.array(b), matrix, u


@pytest.mark.parametrize("alpha,eta", [
    ((0,), ()),
    ((7, 7, 7, 7), (7, 7, 7)),
    ((13, 12, 6, 5), (12, 11, 6)),
    ((100_000_000, 30_000, 200, 0), (99_999_999, 29_999, 199)),
    ((10**9+7, 10**9+3, 10**9), (10**9+3, 10**9+2)),
    ((500, 200, 117, 60, 50, 45, 2, 1), (498, 198, 116, 58, 46, 45, 1)),
])
def test_arrowhead_defect_does_not_charge_a_long_row(alpha, eta):
    d = len(alpha)
    a, b, matrix, u = arrow(alpha, eta)
    np.testing.assert_allclose(u @ u.T, np.eye(d), atol=1e-13)
    np.testing.assert_allclose(u @ matrix, b[:, None]*u, atol=2e-7, rtol=1e-12)
    k = sum(alpha[:-1])-sum(eta)
    schur = sum(matrix[j, -1]**2/(a[j]+d-alpha[-1]) for j in range(d-1))
    assert schur <= k+d+1e-9
    defect = (np.sqrt(b[:, None]+d)-np.sqrt(a+d))*u
    assert np.linalg.norm(defect)**2 <= 3*(k+d)+1e-10


@pytest.mark.parametrize("scale", [1, 1000, 100_000_000])
def test_gt_telescope(scale):
    """The first d-1 input weights of a step match the old outputs."""
    top = [9*scale+10, 8*scale+5, 8*scale+5, 2*scale+2, 3, 1]
    rows = [top]
    while len(rows[-1]) > 1:
        old = rows[-1]
        rows.append([max(old[i+1], x-1-i % 2) for i, x in enumerate(old[:-1])])
    u = np.empty((0, 0))
    old_b = np.array([])
    loose = []
    bound = 0
    for d, alpha in enumerate(reversed(rows), start=1):
        eta = rows[len(rows)-d+1] if d > 1 else []
        a, b, _, step = arrow(alpha, eta)
        np.testing.assert_array_equal(a[:-1]+d, old_b+d-1)
        old_b = b
        padded = np.eye(d)
        padded[:-1, :-1] = u
        u = step @ padded
        loose.append(a[-1]+d)
        bound += sqrt(3*(a[-1]-alpha[-1]+d))
    expected = b+len(rows)
    np.testing.assert_allclose((u**2).T @ expected, loose, atol=1e-7, rtol=1e-12)
    defect = (np.sqrt(expected[:, None])-np.sqrt(loose))*u
    assert np.linalg.norm(defect, 2) <= bound


def model(scale):
    """Rotate a gapped diagonal by angles of inverse square-root size."""
    d = np.array([0., 0., 3., -5., scale, -2*scale])
    u = np.eye(len(d), dtype=complex)
    for i, j in [(0, 4), (1, 5), (1, 2), (3, 4), (2, 5), (4, 5)]:
        t = 0.4/sqrt(1+abs(d[i]-d[j]))
        c, s = np.cos(t), 1j*np.sin(t)
        u[:, [i, j]] = u[:, [i, j]] @ np.array([[c, s], [s, c]])
    h = (u*d) @ u.conj().T
    return d, h, u[:, :2]


@pytest.mark.parametrize("scale", [20, 10**4, 10**8, 10**12])
def test_symmetric_preconditioner_preserves_recoverable_kernel(scale):
    d, h, kernel = model(scale)
    v = h-np.diag(d)
    envelope = np.sqrt(1+np.abs(d[:, None]-d))
    assert np.max(np.abs(v)/envelope) < 1
    b = np.sqrt(1+np.abs(d))
    f = np.diag(1/b)
    vals, eig = np.linalg.eigh(f @ h @ f)
    zero = abs(vals) < 1e-10
    assert zero.sum() == 2
    assert np.max(abs(vals)) < 3
    assert np.min(abs(vals[~zero])) > 0.2
    # Congruence changes the kernel. Filtering it directly as an
    # orthogonal projector on the original data would give a wrong answer.
    q = eig[:, zero]
    proj = q @ q.conj().T
    np.testing.assert_allclose(proj @ (b[:, None]*kernel), b[:, None]*kernel, atol=1e-12)
    recovered, _ = np.linalg.qr(f @ q)
    np.testing.assert_allclose(recovered @ recovered.conj().T,
                               kernel @ kernel.conj().T, atol=1e-12)
    assert np.linalg.norm(proj-kernel @ kernel.conj().T) > 0.1


@pytest.mark.parametrize("mu", [(3, 1), (4, 2), (2, 1, 1)])
def test_shifted_jm_kernel_in_colored_words(mu):
    """Check both signs and the zero test using actual colored swap sums."""
    from itertools import permutations
    from experiments.spin_phase import gamma

    letters = tuple(i for i, n in enumerate(mu) for _ in range(n))
    words = sorted(set(permutations(letters)))
    address = {w: i for i, w in enumerate(words)}
    axes = gamma(len(letters))
    eye = np.eye(len(axes[0]))
    n = len(eye)*len(words)
    diagonal = np.zeros((n, n), complex)
    coupling = np.zeros_like(diagonal)
    for i, g in enumerate(axes[:-1]):
        swap = np.zeros((len(words), len(words)))
        for j, w in enumerate(words):
            out = list(w)
            out[i], out[-1] = out[-1], out[i]
            swap[address[tuple(out)], j] = 1
        diagonal += np.kron(swap, axes[-1])/sqrt(2)
        coupling -= np.kron(swap, g)/sqrt(2)
    ell = diagonal+coupling
    spectrum, vecs = np.linalg.eigh(ell)
    contents = np.arange(len(letters))
    q = contents*(contents+1)/2
    assert np.max(np.min(abs(spectrum[:, None]**2-q), axis=1)) < 1e-10
    bare, basis = np.linalg.eigh(diagonal)
    for z in np.unique(np.r_[np.sqrt(q), -np.sqrt(q)]):
        selected = abs(spectrum-z) < 1e-9
        f = (basis/np.sqrt(1+abs(bare-z))) @ basis.conj().T
        h = ell-z*np.eye(n)
        values, cols = np.linalg.eigh(f @ h @ f)
        zero = abs(values) < 1e-9
        assert zero.sum() == selected.sum()
        image = f @ cols[:, zero]
        expected = vecs[:, selected]
        np.testing.assert_allclose(image @ np.linalg.pinv(image),
                                   expected @ expected.conj().T, atol=2e-11)
