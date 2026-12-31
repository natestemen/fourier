"""Small continuous matrix identities in the physical Bell preparation."""

from itertools import combinations

import numpy as np
import pytest


def _normal(rng, shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


def _eliminate(x):
    z = x.copy()
    rotations = {}
    for i, j in combinations(range(len(x)), 2):
        a, b = z[i, i], z[j, i]
        norm = np.hypot(abs(a), abs(b))
        c = abs(a) / norm
        s = b * np.exp(-1j*np.angle(a)) / norm
        u = np.array([[c, -np.conj(s)], [s, c]])
        rotations[i, j] = u
        z[[i, j]] = u.conj().T @ z[[i, j]]
    np.testing.assert_allclose(np.tril(z, -1), 0, atol=2e-14)
    return np.triu(z), rotations


def _shears(u, x, y):
    a, b = -y, x.copy()
    a += u @ b
    b -= u.conj().T @ a
    a += u @ b
    np.testing.assert_allclose(a, u @ x, atol=3e-14, rtol=0)
    np.testing.assert_allclose(b, u.conj().T @ y, atol=3e-14, rtol=0)
    return a


@pytest.mark.parametrize("d", [1, 2, 5, 8, 11])
def test_leading_minors_and_reverse_panel_order(d):
    rng = np.random.default_rng(687 + d)
    x = _normal(rng, (d, d))
    z, rotations = _eliminate(x)
    phases = np.diag(z) / np.abs(np.diag(z))
    g = np.eye(d, dtype=complex)
    for (i, j), u in rotations.items():
        g[:, [i, j]] = g[:, [i, j]] @ u
    np.testing.assert_allclose(g @ z, x, atol=3e-14, rtol=0)
    q = g * phases
    for k in range(1, d+1):
        product = np.prod(phases[:k]) * np.prod(
            [u[0, 0] for (i, j), u in rotations.items() if i < k <= j])
        np.testing.assert_allclose(np.linalg.det(q[:k, :k]), product, atol=3e-14, rtol=0)

    for width in range(1, d+1):
        w = z.copy()
        panels = [range(i, min(i+width, d)) for i in range(0, d, width)]
        for index in reversed(range(len(panels))):
            panel = panels[index]
            right = panel.stop
            for group in reversed(panels[index:]):
                u = np.eye(d, dtype=complex)
                for i in panel:
                    for j in group:
                        if i < j:
                            u[:, [i, j]] = u[:, [i, j]] @ rotations[i, j]
                trailing = w[:, right:]
                w[:, right:] = _shears(u, trailing, _normal(rng, trailing.shape))
            for i in reversed(panel):
                for j in reversed(range(i+1, d)):
                    assert w[j, i] == 0
                    w[[i, j], i:right] = rotations[i, j] @ w[[i, j], i:right]
        np.testing.assert_allclose(w, x, atol=5e-14, rtol=0)
