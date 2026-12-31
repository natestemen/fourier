"""Finite checks for the Young parity, light-cone, and gate-count proofs."""

from itertools import combinations, permutations, product
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from streaming_induction import (  # noqa: E402
    add_row,
    direct_fourier_matrix,
    direct_induction_matrix,
    fourier_basis,
    induction_bases,
    tableau_contents,
    transversal_words,
)


def permutation(tags):
    """Decode successive one-based ranks into one-line notation."""
    values = []
    for rank in tags:
        values = [v + (v >= rank) for v in values] + [rank]
    return tuple(values)


def star_matrix(group, k, left):
    """Regular action of J_k on values (left) or slots (right)."""
    index = {g: i for i, g in enumerate(group)}
    result = np.zeros((len(group), len(group)))
    for col, g in enumerate(group):
        for a in range(1, k):
            p, q = (g.index(a), g.index(k)) if left else (a - 1, k - 1)
            h = list(g)
            h[p], h[q] = h[q], h[p]
            result[index[tuple(h)], col] = 1
    return result


@pytest.mark.parametrize("n", range(2, 6))
def test_two_regular_actions_and_forbidden_translations(n):
    group = tuple(map(permutation, transversal_words(n)))
    transform = direct_fourier_matrix(n).real
    labels = fourier_basis(n)
    label_index = {x: i for i, x in enumerate(labels)}
    swap = [label_index[shape, q, p] for shape, p, q in labels]
    inverse = [group.index(tuple(g.index(i) + 1 for i in range(1, n + 1)))
               for g in group]
    np.testing.assert_allclose(transform[swap], transform[:, inverse], atol=2e-13)
    for k in range(2, n + 1):
        signs = []
        for left in (True, False):
            star = star_matrix(group, k, left)
            contents = np.array([tableau_contents(p if left else q)[k - 1]
                                 for _, p, q in labels])
            np.testing.assert_allclose(transform @ star, contents[:, None] * transform,
                                       atol=2e-13)
            sign = transform.T @ (np.sign(contents)[:, None] * transform)
            weights = sign[star == 1]
            np.testing.assert_allclose(weights, weights[0], atol=2e-13)
            m = k - 1
            assert m * weights[0] ** 2 >= m / (2*m - 1) - 2e-13
            signs.append(sign)
        gap = np.linalg.norm(signs[0] - signs[1], axis=0)
        for g, distance in zip(group, gap):
            if set(g[:k]) != set(range(1, k + 1)) and (
                k == 2 or set(g[:k - 1]) == set(range(1, k))
            ):
                assert distance > 1
            if g[2:] == tuple(range(3, n + 1)):
                assert distance < 2e-13


@pytest.mark.parametrize("k", range(3, 10))
def test_pair_reflection_across_all_sizes_of_split(k):
    pairs = list(permutations(range(k), 2))
    rows = np.array([i for i, _ in pairs])
    star = np.zeros((len(pairs), len(pairs)))
    for pos, (i, j) in enumerate(pairs):
        star[pairs.index((j, i)), pos] = 1
        for h in range(k):
            if h not in (i, j):
                star[pairs.index((h, j)), pos] = 1
    values, vectors = np.linalg.eigh(star)
    minus_two = vectors[:, np.isclose(values, -2)]
    assert minus_two.shape[1] == (k - 1) * (k - 2) // 2
    reflection = np.eye(len(pairs)) - 2 * minus_two @ minus_two.T
    for size in range(1, k // 2 + 1):
        u = np.zeros(k)
        u[0] = 1
        if size > 1:
            u[0], u[1] = 1 / sqrt(2), -1 / sqrt(2)
        v = np.zeros(k)
        v[-2:] = [1 / sqrt(2), -1 / sqrt(2)]
        x = np.array([u[i] * v[j] for i, j in pairs])
        out = reflection @ x
        other = np.linalg.norm(out[rows >= size])
        assert other == pytest.approx(sqrt(1 - 1 / k**2) if size == 1 else 1)
        assert other > sqrt(3) / 2


def test_nonconstant_diagonal_signs_on_s3():
    group = tuple(permutations(range(1, 4)))
    operators = []
    for k in (2, 3):
        values, vectors = np.linalg.eigh(star_matrix(group, k, False))
        operators.append((vectors * np.sign(values.round())) @ vectors.T)
    for signs in product((-1, 1), repeat=len(group)):
        commutator = np.subtract.outer(signs, signs)
        gap = max(np.linalg.norm(commutator * op, axis=0).max() for op in operators)
        assert (gap > 1) == (len(set(signs)) > 1)


def binary_rank(rows):
    pivots = {}
    for row in rows:
        while row:
            bit = row.bit_length()
            if bit not in pivots:
                pivots[bit] = row
                break
            row ^= pivots[bit]
    return len(pivots)


def encode_tableau(boxes, width):
    shape = ()
    code = 0
    for row, col in boxes:
        shape = add_row(shape, row)  # checks addability
        assert shape[row - 1] == col
        code = (code << (2 * width)) | (row << width) | col
    return shape, code


@pytest.mark.parametrize("n", (6, 9, 16, 33, 65))
def test_affine_dimension_from_two_column_diagrams(n):
    w = n.bit_length()
    vectors = []
    required = 0
    for j in range(5, n):
        count = (j - 1) // 2
        required += 4 * (count - 1).bit_length()
        for transpose in (False, True):
            differences = []
            for a in range((j + 2) // 2, j):
                prefix = [(row, col) for row in range(1, a)
                          for col in range(1, 2 + (row <= j - a))]
                assert len(prefix) == j - 1
                suffix = [(1, 4 + k) for k in range(n - j - 1)]
                pair = [(1, 3), (a, 1)]
                labels = []
                for order in (pair, pair[::-1]):
                    boxes = prefix + order + suffix
                    if transpose:
                        boxes = [(col, row) for row, col in boxes]
                    labels.append(encode_tableau(boxes, w))
                assert labels[0][0] == labels[1][0]
                differences.append(labels[0][1] ^ labels[1][1])
            assert len(set(differences)) == count
            for diff in differences:
                value = diff ^ differences[0]
                vectors.extend((value, value << (2 * n * w)))
    assert binary_rank(vectors) >= required


@pytest.mark.parametrize("transpose", [False, True])
def test_induction_witness_on_s9(transpose):
    # The fixed right S_8 type leaves a 63-dimensional induced module.
    shape = (7, 1) if transpose else (2,) + (1,) * 6
    inputs, outputs = induction_bases(shape)
    f = direct_induction_matrix(shape).real
    np.testing.assert_allclose(f.T @ f, np.eye(63), atol=2e-13)
    coordinates = [y.word.count(y.word[-1]) if transpose else y.word[-1]
                   for y in outputs]
    ones = (np.array(coordinates) & 4) != 0
    for b in range(3):
        phase = np.array([(-1) ** ((slot >> b) & 1) for slot, _ in inputs])
        # Norm one means a unit vector goes entirely from output 0 to 1.
        block = (f[ones] * phase) @ f[~ones].T
        assert np.linalg.norm(block, ord=2) == pytest.approx(1, abs=2e-13)


def test_explicit_exterior_witness_on_s9():
    # Independently realize the hook inside Λ⁶ C⁸ using sorted wedge bases.
    m, r = 8, 6
    basis = list(combinations(range(m), r))
    smaller = list(combinations(range(m), r - 1))
    contractions = np.zeros((m, len(smaller), len(basis)))
    for j, word in enumerate(basis):
        for pos, k in enumerate(word):
            contractions[k, smaller.index(word[:pos] + word[pos+1:]), j] = (-1)**pos

    signs = (-1.) ** np.arange(1, m + 1)
    factors = []
    for s in (-1, 1):
        e = np.eye(m)[:, signs == s]
        factors.append(np.linalg.qr(e[:, 1:] - e[:, :1])[0])
    wedge = np.column_stack(factors)
    u = np.array([np.linalg.det(wedge[list(word)]) for word in basis])
    ju = (contractions @ u) / sqrt(r)
    np.testing.assert_allclose(ju.sum(axis=0), 0, atol=1e-13)
    np.testing.assert_allclose(np.einsum("kij,ki,k->j", contractions, ju, signs),
                               0, atol=1e-13)
    # Embed each fiber by wedging with the normalized centered e_k.
    centered = (contractions - contractions.mean(axis=0)) / sqrt(1 - 1/m)
    v = np.zeros((m + 1, len(basis)))
    v[:m] = np.einsum("kij,ki->kj", centered, ju)
    assert np.linalg.norm(v) == pytest.approx(1)

    # In the (i k) coset basis the diagonal block at k is Σ_{a≠k}(a k)
    # on the exterior power, and the blocks between k and i are identities.
    diagonal = np.zeros((m, len(basis), len(basis)))
    for k, a in permutations(range(m), 2):
        for j, word in enumerate(basis):
            moved = tuple(a if x == k else k if x == a else x for x in word)
            parity = sum(x > y for x, y in combinations(moved, 2))
            diagonal[k, basis.index(tuple(sorted(moved))), j] += (-1)**parity

    def jm(x):
        y = np.empty_like(x)
        y[:m] = np.einsum("kij,kj->ki", diagonal, x[:m]) + x[m]
        y[m] = x[:m].sum(axis=0)
        return y

    p = v.copy()
    for root in (2, 0, -7):
        p = jm(p) - root * p
    np.testing.assert_allclose(p, 0, atol=2e-12)
    flipped = v.copy()
    flipped[:m] *= signs[:, None]
    np.testing.assert_allclose(jm(flipped), -6 * flipped, atol=2e-13)


@pytest.mark.parametrize("bits", [
    ((257, 0, 3), (257, 1, 3)),
    ((257, 0, 3), (257, 0, 4), (257, 1, 3)),
    ((257, 0, 3), (258, 1, 3), (259, 1, 4)),
    ((257, 0, 4), (258, 1, 3), (259, 0, 4), (260, 1, 4), (261, 0, 3)),
    ((257, 0, 3), (257, 0, 4), (258, 0, 3), (262, 0, 4), (263, 0, 3)),
])
def test_local_patterns_for_one_qubit_trees(bits):
    """Build the two families in young-flow.md, including repeated labels."""
    labels = sorted({i for i, _, _ in bits})
    patterns = set()
    for axis in (0, 1):
        chosen = [(i, b) for i, a, b in bits if a == axis]
        for assignment in product((0, 1), repeat=len(chosen)):
            rows = {i: j + 2 for j, i in enumerate(labels)}
            for (i, b), bit in zip(chosen, assignment):
                rows[i] |= bit << b
            shape = tuple(sum(r > h for r in rows.values())
                          for h in range(1, max(rows.values())))
            assert sum(shape) < 256
            coordinates = {}
            for i in range(sum(shape) + 1, max(labels) + 1):
                row = rows.get(i, 1)
                shape = add_row(shape, row)
                pos = row, shape[row - 1]
                coordinates[i] = pos[::-1] if axis else pos
            pattern = tuple((coordinates[i][a] >> b) & 1 for i, a, b in bits)
            assert all(x == 0 for x, (_, a, _) in zip(pattern, bits) if a != axis)
            patterns.add(pattern)
    x = sum(a == 0 for _, a, _ in bits)
    assert len(patterns) == 2**x + 2**(len(bits) - x) - 1
