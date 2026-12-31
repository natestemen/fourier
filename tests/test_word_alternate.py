"""Finite Young-matrix checks for the normalized permutation lower bound."""

from itertools import permutations, product

import numpy as np
import pytest

from experiments.generator_barrier import transpositions


def swap(ops, a, b):
    return ops[min(a, b), max(a, b)]


@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 1), (4, 1, 1), (2, 2, 2)])
def test_reversed_gram_and_leaf_contents(shape):
    ops = transpositions(shape)
    leaves = range(1, sum(shape))
    k = max(len(shape), shape[0])
    zeros = np.zeros_like(ops[0, 1])
    f = np.block([
        [swap(ops, j, l) if j != l else zeros for l in leaves] for j in leaves
    ])
    x = np.block([
        [ops[0, j] if j == l else zeros for l in leaves] for j in leaves
    ])
    gram = np.block([[ops[0, l] @ ops[0, j] for l in leaves] for j in leaves])
    np.testing.assert_allclose(gram, np.eye(len(x)) + x @ f, atol=1e-12)
    spectrum = np.linalg.eigvalsh(f)
    np.testing.assert_allclose(spectrum, np.rint(spectrum), atol=1e-12)
    assert np.max(np.abs(spectrum)) <= k + 1e-12
    assert np.linalg.norm(gram, 2) <= k + 1 + 1e-12


def test_two_disjoint_stars_with_complex_coefficients():
    ops = transpositions((3, 2, 1))
    indices = list(product((1, 2), (4, 5)))
    mats = [ops[0, a] @ ops[3, b] for a, b in indices]
    g1 = np.block([
        [ops[0, c] @ ops[0, a] * (b == d) for c, d in indices] for a, b in indices
    ])
    g2 = np.block([
        [ops[3, d] @ ops[3, b] * (a == c) for c, d in indices] for a, b in indices
    ])
    rng = np.random.default_rng(52)
    alpha = rng.normal(size=4) + 1j*rng.normal(size=4)
    t = sum(z * mat for z, mat in zip(alpha, mats))
    v = np.kron(alpha.conj()[:, None], np.eye(len(t)))
    np.testing.assert_allclose(t.conj().T @ t, v.conj().T @ g1 @ g2 @ v, atol=1e-12)
    assert np.linalg.norm(t, 2) <= 4 * np.linalg.norm(alpha)


def test_star_moment_collisions_and_partial_trace():
    ops = transpositions((3, 2))
    leaves = range(1, 5)
    d = len(ops[0, 1])
    rng = np.random.default_rng(91)
    ys = {}
    for j in leaves:
        y = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
        ys[j] = y / np.linalg.norm(y, 2)
    t = sum(np.kron(ys[j], ops[0, j]) for j in leaves) / len(leaves)
    k = 4
    p = np.linalg.matrix_power(t.conj().T @ t, k // 2)
    traced = np.trace(p.reshape(2, d, 2, d), axis1=0, axis2=2)
    total = np.zeros_like(traced)
    for labels in product(leaves, repeat=k):
        repeats = k - len(set(labels))
        g = max(k // 2 - 2*repeats, 0)
        good = [i for i in range(0, k, 2)
                if labels.count(labels[i]) == labels.count(labels[i+1]) == 1]
        assert len(good) >= g
        selected = good[:g]
        side = np.eye(2)
        prefix = tail = np.eye(d)
        for i, j in enumerate(labels):
            side = side @ (ys[j] if i % 2 else ys[j].conj().T)
            if i in selected:
                tail = tail @ swap(ops, j, labels[i+1])
            else:
                prefix = prefix @ ops[0, j]
        total += np.trace(side) * (prefix @ tail) / len(leaves)**k
    np.testing.assert_allclose(total, traced, atol=1e-12)
    assert np.linalg.norm(t, 2)**k <= 2 * np.linalg.norm(traced, 2) + 1e-12


def test_grouping_moving_terms_with_matrix_coefficients():
    letters = tuple(range(4))
    group = list(permutations(letters))

    def compose(p, q):
        return tuple(p[x] for x in q)

    def tr(a, b):
        return tuple(b if x == a else a if x == b else x for x in letters)

    identity = np.eye(len(group))
    reg = {p: identity[:, [group.index(compose(p, q)) for q in group]] for p in group}
    rng = np.random.default_rng(14)
    weights = {p: rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)) for p in group}
    original = sum(np.kron(weights[p], reg[p]) for p in group)
    norm = np.linalg.norm(original, 2)
    moving = sum(np.kron(weights[p], reg[p]) for p in group if p[0] != 0)
    recovered = np.zeros_like(original)
    for j in letters[1:]:
        for a in set(letters) - {j}:
            c = sum(np.kron(weights[compose(tr(0, a), compose(p, tr(0, j)))], reg[p])
                    for p in group if p[j] == j and p[0] == 0)
            assert np.linalg.norm(c, 2) <= norm + 1e-12
            recovered += (np.kron(np.eye(2), reg[tr(0, a)]) @ c
                          @ np.kron(np.eye(2), reg[tr(0, j)]))
    np.testing.assert_allclose(recovered, moving, atol=1e-12)


def test_duplicate_representation_defeats_dimension_free_decay():
    ops = transpositions((3, 2, 1))
    dim = len(ops[0, 1])
    bell = np.eye(dim).ravel() / np.sqrt(dim)
    for j in range(1, 6):
        x = ops[0, j]
        np.testing.assert_allclose(np.kron(x, x) @ bell, bell, atol=1e-12)
