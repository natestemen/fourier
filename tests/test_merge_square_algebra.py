"""Square-spectator incidence, Young lines and the width obstruction."""

from bisect import bisect_left
from itertools import permutations, product
from math import factorial

import numpy as np
import pytest
import sympy as sp

from experiments import square_recoupling as sr


SQUARE = (2, 2)


def _shape(word):
    rows = []
    for x in word:
        for row in rows:
            j = bisect_left(row, x)
            if j == len(row):
                row.append(x)
                break
            row[j], x = x, row[j]
        else:
            rows.append([x])
    return tuple(map(len, rows))


def _target(eta, lam):
    return tuple(2 + x for x in (lam + (0, 0))[:2]) + eta


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_classical_arrow(k):
    seen = set()
    for w in permutations(range(4 + k)):
        if _shape(w[:4]) != SQUARE or _shape(x for x in w if x < 4) != SQUARE:
            continue
        alpha = _shape(w[4:])
        beta = _shape(x for x in w if x >= 4)
        if max(len(alpha), len(beta)) > 2:
            continue
        eta = _shape(x for x in w[4:] if x < 4)
        lam = _shape(x for x in w[4:] if x >= 4)
        assert _shape(w) == _target(eta, lam)
        seen.add((alpha, beta, eta, lam))
    marks = [a for a in sr.shapes(k) if len(a) <= 2]
    expected = {
        (a, b, i.eta, i.omega)
        for a, b in product(marks, repeat=2)
        for i in sr.channels(SQUARE, SQUARE, a, b)[0]
    }
    assert seen == expected


def _content(lam):
    return sum(j - i for i, length in enumerate(lam) for j in range(length))


def _ordinary(alpha, beta):
    inputs, outputs, cross = sr.kernel(SQUARE, SQUARE, alpha, beta)
    # The spectral sum gives the physical transposition operator, with
    # all outgoing signs discarded. Only its one-edge blocks go into Z.
    kt = cross.T @ np.diag([_content(o.t) for o in outputs]) @ cross
    return inputs, outputs, cross, kt


def _incidence(labels, kt):
    n = np.zeros_like(kt)
    for j, y in enumerate(labels):
        for i, x in enumerate(labels):
            if sum(y.eta) == sum(x.eta) + 1 and all(
                a <= b for a, b in zip(x.eta, y.eta + (0, 0))
            ):
                n[j, i] = kt[j, i] / (2 + _content(y.eta) - _content(x.eta))
    assert not np.any(np.linalg.matrix_power(n, 5))
    return sum(np.linalg.matrix_power(n, q) / factorial(q) for q in range(5))


def _determinant_columns(z):
    gram = z.T @ z
    u = np.empty_like(z)
    for i in range(len(z)):
        num = np.vstack((gram[:i, :i+1], z[0, :i+1]))
        den = np.sqrt(np.linalg.det(gram[:i, :i]) * np.linalg.det(gram[:i+1, :i+1]))
        for j in range(len(z)):
            num[-1] = z[j, :i+1]
            u[j, i] = np.linalg.det(num) / den
    return u


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_determinants_recover_ordinary_total_lines(k):
    marks = [a for a in sr.shapes(k) if len(a) <= 2]
    orientation = {}
    for a, b in product(marks, repeat=2):
        labels, outputs, cross, kt = _ordinary(a, b)
        assert len(labels) <= 10
        if not labels:
            continue
        z = _incidence(labels, kt)
        totals = [o.t for o in outputs]
        rows = [totals.index(_target(x.eta, x.omega)) for x in labels]
        for i, x in enumerate(labels):
            gauge = orientation.setdefault((x.eta, x.omega), {})
            gauge[a, b] = (-1)**sum(x.eta) * np.sign(cross[rows[i]] @ z[:, i])
        # Reversing ties must leave the same oriented lines.
        for direction in (1, -1):
            order = sorted(range(len(labels)), key=lambda i: (sum(labels[i].eta), direction*i))
            u = _determinant_columns(z[:, order])
            expected = cross[np.array(rows)[order]].T
            signs = np.sign((expected * z[:, order]).sum(axis=0))
            np.testing.assert_allclose(u, expected * signs, atol=2e-12)
            np.testing.assert_allclose(u.T @ u, np.eye(len(labels)), atol=2e-12)
    for gauge in orientation.values():
        seed = next(iter(gauge))[0]
        for (a, b), sign in gauge.items():
            assert sign != 0 and sign == gauge[a, seed] * gauge[b, seed]


def test_forbidden_width_exactly():
    # In original coordinates K has negative diagonal. Orient the edges
    # positively, reversing the sign of the middle vector after parity.
    labels, _, _, kt = _ordinary((1, 1, 1), (1, 1, 1))
    assert [sum(i.omega) for i in labels] == [1, 2, 3]
    root = sp.sqrt(3)
    k = sp.Matrix([[-3, 2*root, 0], [2*root, -5, 2*root], [0, 2*root, -3]])
    np.testing.assert_allclose(np.abs(kt), np.abs(np.array(k, dtype=float)), atol=2e-12)
    n = sp.Matrix([[0, 2*root, 0], [0, 0, root], [0, 0, 0]])
    v = (sp.eye(3) + n + n*n/2)[:, -1]
    assert v == sp.Matrix([3, root, 1])
    assert sp.Matrix.hstack(v, k*v).rank() == 2
    # The published incidence rule fails to produce a pure Young line.
    np.testing.assert_allclose(np.abs(_incidence(labels, kt)[:, -1]),
                               np.array(v, dtype=float).ravel(), atol=2e-12)
