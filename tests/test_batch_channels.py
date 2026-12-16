"""Independent checks for the displacement and matrix-valued resolvent."""

from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from batch_channels import channels  # noqa: E402
from streaming_induction import partitions, removable_rows, remove_row  # noqa: E402


def _subshapes(T, depth):
    yield T
    if depth:
        for row in removable_rows(T):
            yield from _subshapes(remove_row(T, row), depth-1)


def _check(S, T):
    w = channels(S, T)
    unitary = np.column_stack((w.phi, w.c))
    np.testing.assert_allclose(unitary.T @ unitary, np.eye(len(w.y)), atol=1e-13)
    np.testing.assert_allclose(w.displacement(), w.phi @ w.psi, atol=1e-13)
    np.testing.assert_allclose(w.c.T @ (w.y[:, None]*w.c), np.diag(w.x), atol=1e-13)
    np.testing.assert_allclose(w.phi.T @ (w.y[:, None]*w.phi), w.kernel(), atol=1e-13)
    np.testing.assert_allclose(w.channel_gram(), w.psi @ w.psi.T, atol=1e-13)
    for i in range(w.b-1):
        a, b, c = w.actions(i)
        np.testing.assert_allclose(w.phi @ a, c @ w.phi, atol=1e-13)
        np.testing.assert_allclose(w.c @ b, c @ w.c, atol=1e-13)
        np.testing.assert_allclose(w.psi @ b, a @ w.psi, atol=1e-13)
    for z in (0.5, 1.25+1.5j):
        f = w.phi.T @ (w.phi / (z-w.y[:, None]))
        np.testing.assert_allclose(f @ w.inverse_resolvent(z), np.eye(len(w.stars)), atol=1e-12)


@pytest.mark.parametrize("n", range(7))
def test_every_small_skew_window_through_four_insertions(n):
    for shape in partitions(n):
        T = tuple(shape)
        for S in set(_subshapes(T, 3)):
            _check(S, T)


def test_five_insertions_and_repeated_contents():
    _check((1,), (3, 2))
    _check((), (2, 2))


def test_three_insertions_need_two_standard_channels():
    w = channels((4, 2), (5, 3))
    row = w.standard_projection(w.incoming)
    np.testing.assert_allclose(row @ row, row, atol=1e-14)
    singular = np.linalg.svd(w.displacement() @ row, compute_uv=False)
    np.testing.assert_allclose(singular[:2]**2, [10., 3.], atol=1e-13)
    np.testing.assert_allclose(singular[2:], 0., atol=1e-13)
    star_row = w.standard_projection(w.stars)
    np.testing.assert_allclose(np.linalg.eigvalsh(star_row @ w.kernel() @ star_row),
                               [-1, 0, 0, 0, 0, 1], atol=1e-13)


def test_coincident_poles_leave_a_nonzero_standard_block():
    w = channels((1,), (2, 1))
    resonance = w.c[np.ix_(w.y == 0, w.x == 0)]
    np.testing.assert_allclose(resonance, np.array([[-1, -np.sqrt(3)], [-np.sqrt(3), 1]])/4,
                               atol=1e-14)
    np.testing.assert_allclose(w.displacement()[np.ix_(w.y == 0, w.x == 0)], 0., atol=1e-14)
    np.testing.assert_allclose(resonance.T @ resonance, np.eye(2)/4, atol=1e-14)


@pytest.mark.parametrize("b", [2, 3, 4])
def test_independent_boxes_force_full_channel_rank(b):
    S = tuple(range(2*b, 0, -1))
    T = tuple(width + (i < b-1) for i, width in enumerate(S))
    w = channels(S, T)

    assert len(w.stars) == factorial(b)
    smallest = np.linalg.eigvalsh(w.psi @ w.psi.T)[0]
    assert smallest >= 3*b - 1e-12


def test_invalid_skew_window_rejected():
    with pytest.raises(ValueError, match="contained"):
        channels((2, 1), (1, 1, 1))


@pytest.mark.parametrize("S,T", [((4, 2), (5, 3)), ((1,), (2, 1)), ((3, 1), (4, 2))])
def test_standard_channel_resolvents_do_not_share_a_fixed_eigenbasis(S, T):
    w = channels(S, T)
    p, q = w.stars[0][1][1:]
    proj = w.standard_projection(w.stars)
    vals, vectors = np.linalg.eigh(proj @ w.kernel() @ proj)
    np.testing.assert_allclose(vals[[0, -1]], [-1, 1], atol=1e-14)
    row = vectors[:, [0, -1]]
    a = np.diag([-1, 1])
    b = row.T @ w.channel_gram() @ row - sum(S)*np.eye(2)
    np.testing.assert_allclose(b.diagonal(), [(1-p-q)/2, (1+p+q)/2], atol=1e-13)
    np.testing.assert_allclose(b[0, 1]**2, 3*((p-q)**2-1)/4, atol=1e-13)
    np.testing.assert_allclose(np.trace(a @ b), p+q, atol=1e-13)
    for z in (0.5, 1.5):
        actual = row.T @ w.kernel(z) @ row
        expected = ((z-p-q)*a+b)/((z-p)*(z-q))
        np.testing.assert_allclose(actual, expected, atol=1e-13)
    g, h = (row.T @ w.inverse_resolvent(z) @ row for z in (0.5, 1.5))
    assert np.linalg.norm(g @ h - h @ g) > 1e-5
