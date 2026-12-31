"""Square packet compression, the reserve lift and normalized exchange pulses."""
from functools import cache
from itertools import permutations, product
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import hecke_barrier as hb
from experiments.young_subgroup_extension import lr_count


@cache
def _distinct_guard():
    labels = [(p, q) for a in hb.shapes(4) for p in hb.tableaux(a) for q in hb.tableaux(a)]
    columns = [labels.index((p, (1, 2, 1, 2))) for p in hb.tableaux((2, 2))]
    return hb.fourier(4, 0.).T[:, columns]


def _guard(blanks):
    # Identify the largest letters as identical blanks using normalized orbits.
    letters = tuple(range(1, 5-blanks)) + (0,)*blanks
    rows = list(permutations(letters))
    words = sorted(set(rows))
    orbit = np.array([[x == y for y in words] for x in rows])/sqrt(factorial(blanks))
    image = orbit.T @ _distinct_guard()
    values, vecs = np.linalg.eigh(image @ image.T)
    np.testing.assert_allclose(values, np.rint(values), atol=1e-14)
    return words, vecs[:, values > .5]


@pytest.mark.parametrize("h,expected", [(0, [1, 1]), (1, [0, 2]), (2, [0])])
def test_guard_deletion_and_symmetric_lift(h, expected):
    words, before = _guard(h)
    targets, after = _guard(h+1)
    assert (before.shape[1], after.shape[1]) == (2, 2, 1, 0)[h:h+2]
    # A specified deleted target. Its reverse inserts the same name.
    deletion = np.zeros((len(targets), len(words)))
    for i, word in enumerate(words):
        deletion[targets.index(tuple(0 if x == 4-h else x for x in word)), i] = 1
    compact = after.T @ deletion @ before
    np.testing.assert_allclose(np.linalg.eigvalsh(compact.T @ compact), expected, atol=1e-13)

    slots = list(permutations(range(4), h))
    larger = list(permutations(range(4), h+1))
    move = np.array([[y[:-1] == x for x in slots] for y in larger])
    physical = np.kron(deletion, move)/sqrt(4-h)
    start = np.kron(before, np.ones((len(slots), 1))/sqrt(len(slots)))
    end = np.kron(after, np.ones((len(larger), 1))/sqrt(len(larger)))
    np.testing.assert_allclose(physical @ start, end @ compact, atol=1e-13)
    np.testing.assert_allclose(physical.T @ end, start @ compact.T, atol=1e-13)


def test_one_contact_and_repeated_contact():
    words = sorted(permutations(range(5)), key=lambda x: x[-1])
    ids = {w: i for i, w in enumerate(words)}
    code = np.kron(np.eye(5), _distinct_guard())
    compressed = []
    for slot in range(4):
        rows = [ids[hb.swap(w, slot, 4)] for w in words]
        compressed.append(code.T @ code[rows])
        np.testing.assert_allclose(code.T @ code[rows][rows], np.eye(10), atol=1e-13)
    mean = sum(compressed)/4
    for one in compressed:
        np.testing.assert_allclose(one, mean, atol=1e-13)
    np.testing.assert_allclose(mean @ mean, np.eye(10)/4, atol=1e-13)


@cache
def _types(packets, r):
    if packets == 0:
        return {()} if r == 0 else set()
    if packets == 1:
        return {shape for occupied in (0, 1) if 0 <= r-occupied <= 4
                for low in hb.shapes(r-occupied) for high in hb.shapes(4-r+occupied)
                if lr_count(low, high, (2, 2))
                for shape in hb.shapes(r) if lr_count(low, (1,)*occupied, shape)}
    return {shape for t in range(min(5, r)+1)
            for left in _types(1, t) for right in _types(packets-1, r-t)
            for shape in hb.shapes(r) if lr_count(left, right, shape)}


def _content(shape):
    return sum(j-i for i, row in enumerate(shape) for j in range(row))


@pytest.mark.parametrize("a,b", [(1, 1), (1, 2)])
def test_all_prefix_extrema_from_lr_products(a, b):
    for r, s in product(range(5*a+1), range(5*b+1)):
        spectrum = {_content(t)-_content(x)-_content(y)
                    for x in _types(a, r) for y in _types(b, s)
                    for t in hb.shapes(r+s) if lr_count(x, y, t)}
        bound = min(r, 3*a)*min(s, 3*b) + max(0, r-3*a)*max(0, s-3*b)
        assert (min(spectrum), max(spectrum)) == (-bound, bound)


def test_diagonal_kicks_in_chronological_order():
    # Two singletons per half give a small noncommuting pulse check.
    words = list(permutations(range(4)))
    full = moved = prefix = np.eye(len(words))
    for j in range(1, 4):
        exchange = np.zeros_like(full)
        for col, w in enumerate(words):
            for i, k in product((0, 1), (2, 3)):
                if max(w[i], w[k]) <= j:
                    exchange[words.index(hb.swap(w, i, k)), col] += 1
        kick = np.diag([np.exp(.37j*j*(w.index(j) >= 2)) for w in words])
        full = expm(1j*exchange/4) @ kick @ full
        prefix = kick @ prefix
        moved = expm(1j*prefix.conj().T @ exchange @ prefix/4) @ moved
    np.testing.assert_allclose(prefix @ moved, full, atol=1e-13)


def test_last_value_barrier_in_maximal_sector():
    # Smaller equal children for a direct projector calculation on all words.
    # Select the (2,1) x (2,1) maximal join into (4,2) using class sums.
    words = list(permutations(range(6)))
    indices = {w: i for i, w in enumerate(words)}
    left = np.zeros((720, 720))
    right = np.zeros_like(left)
    cross = np.zeros_like(left)
    for i in range(6):
        for j in range(i):
            mat = left if i < 3 else (cross if j < 3 else right)
            mat[[indices[hb.swap(w, j, i)] for w in words], np.arange(720)] += 1
    # Project onto simultaneous kernels of the two child sums, which
    # both have eigenvalue zero in (2,1), and top cross eigenvalue 5.
    from scipy.sparse import csr_matrix, eye
    from scipy.sparse.linalg import expm_multiply

    identity = eye(len(words))
    a, b, x = map(csr_matrix, (left, right, cross))
    projector = (identity-a@a/9) @ (identity-b@b/9)
    spectrum = {_content(t) for t in hb.shapes(6) if lr_count((2, 1), (2, 1), t)}
    assert max(spectrum) == 5
    for c in sorted(spectrum - {5}):
        projector = projector @ ((x-c*identity)/(5-c))
    assert np.isclose(projector.diagonal().sum(), 9*2*2)
    p = np.array([int(w.index(5) >= 3) for w in words])
    actual = projector @ projector.multiply(p[:, None]) - .5*projector
    assert np.max(np.abs(actual.data)) < 1e-12
    z = p * np.random.default_rng(176).normal(size=len(words))
    z /= np.linalg.norm(z)
    assert np.linalg.norm(projector @ expm_multiply(.35j*x, z)) <= 1/sqrt(2)+1e-12
