"""Check clean reset of a copied Young index, including opaque copies and signs."""

from itertools import permutations
from math import comb, log2, sqrt

import numpy as np
import pytest

from experiments.one_sided import decode, irreducible_frames
from experiments.seed_both import reference
from experiments.streaming_induction import partitions, tableaux, young_generator
from experiments.tableau_reset import (
    Move, cells, contents, cut, exchange, local_reset, physical_reset,
    sign_of_sum, sort_schedule,
)


def verify_schedule(word):
    initial = cells(word)
    order = initial
    budget = 0
    for layer in sort_schedule(word):
        touched = set()
        for g in layer:
            new = set(range(g.start, g.end))
            assert not new.intersection(touched)
            touched.update(new)
            assert order[g.start:g.end] == g.a+g.b
            assert g.gap >= len(g.a)+len(g.b)
            assert g.probability >= 0.75
            order = g.swap(order)
            budget += len(g.a)*len(g.b)
    assert order == tuple(sorted(initial))
    assert budget == sum(a > b for i, a in enumerate(word) for b in word[i+1:])


@pytest.mark.parametrize("n", range(2, 10))
def test_exhaustive_standard_sort(n):
    for s in partitions(n):
        for t in tableaux(tuple(s)):
            verify_schedule(t)


@pytest.mark.parametrize("d", (4, 8, 16, 32))
def test_parallel_square_ledger(d):
    word = tuple(range(1, d+1))*d
    n = d*d
    layers = sort_schedule(word)
    gates = [g for layer in layers for g in layer]
    assert comb(d, 2)**2 == sum(len(g.a)*len(g.b) for g in gates)
    assert len(gates) <= 4*n*log2(d)**2
    assert len(layers) <= 4*d*log2(d)**2
    assert max(len(g.a) for g in gates) >= d//2
    assert all(g.gap >= len(g.a)+len(g.b) for g in gates)


@pytest.mark.parametrize("shape", [(3, 2, 1), (3, 3, 1), (2, 2, 2), (4, 2)])
def test_scalar_tests_at_every_move(shape):
    basis = tableaux(shape)
    for t in basis:
        order = cells(t)
        v = np.eye(len(basis))[:, basis.index(t)]
        for layer in sort_schedule(t):
            for g in layer:
                order = g.swap(order)
                target = basis.index(tuple(r for r, c in order))
                assert abs((exchange(shape, g) @ v)[target]-sqrt(g.probability)) < 1e-11
                v = local_reset(shape, g) @ v
                np.testing.assert_allclose(v, np.eye(len(basis))[:, target], atol=2e-11)


def test_two_nontrivial_internal_orders():
    # Both pairs can occur in either order. Even below the scheduler's
    # sufficient gap of four, the two scalar marks still work.
    shape = (4, 3, 2, 1)
    basis = tableaux(shape)
    a = ((3, 2), (4, 1))
    b = ((1, 4), (2, 3))
    g = Move(6, a, b)
    assert g.gap == 2 and g.probability > 0.5
    # Restrict to a small invariant interval before forming the dense products.
    pre = (1, 1, 1, 2, 2, 3)
    ix = [i for i, w in enumerate(basis) if w[:6] == pre]
    view = np.ix_(ix, ix)
    p = cut(shape, 6, 2, sum(contents(a)))[view]
    q = cut(shape, 6, 2, sum(contents(b)))[view]
    assert np.trace(p) == np.trace(q) == 4
    u = np.eye(len(ix))
    for i in [8, 7, 9, 8]:
        u = young_generator(shape, i)[view] @ u
    fixed = u @ sign_of_sum(p, u.T @ q @ u)
    for i, j in enumerate(ix):
        if p[i, i]:
            t = basis[j]
            expected = t[:6]+t[8:]+t[6:8]
            k = ix.index(basis.index(expected))
            assert abs(u[k, i]-sqrt(g.probability)) < 1e-13
            np.testing.assert_allclose(fixed[:, i], np.eye(len(ix))[:, k], atol=1e-13)


def words_and_generators(content):
    words = tuple(sorted(set(permutations(content))))
    index = {w: i for i, w in enumerate(words)}
    ops = []
    for j in range(len(content)-1):
        g = np.zeros((len(words),)*2)
        for i, w in enumerate(words):
            x, y = w[j:j+2]
            v = w[:j]+(y, x)+w[j+2:]
            g[index[v], i] = -1 if x == y < 0 else 1
        ops.append(g)
    return words, tuple(ops)


@pytest.mark.parametrize("content", [
    (-1, -1, 1, 1), (-1, -1, 1, 1, 2, 2), (-2, -1, 1, 2), (-2, -1, 1, 2, 3)
])
def test_original_word_wires_arbitrary_gauge(content):
    words, ops = words_and_generators(content)
    n = len(content)
    frames = irreducible_frames(n, ops, seed=187)
    result = {}
    for shape, f in frames.items():
        rows = []
        row_reading = tableaux(shape).index(tuple(sorted(tableaux(shape)[0])))
        for j, t in enumerate(tableaux(shape)):
            # After copying a label with an arbitrary dirty instrument and
            # reversing it, the projected physical word can be arbitrary here.
            v = f[j].conj().T
            moved = physical_reset(t, ops) @ v
            np.testing.assert_allclose(moved, f[row_reading].conj().T, atol=1e-11)
            rows.append(moved @ f[j])
        result[shape] = np.array(rows)
    flat = np.vstack([u.reshape(-1, len(words)) for u in result.values()])
    np.testing.assert_allclose(flat.conj().T @ flat, np.eye(len(words)), atol=1e-11)
    if len(set(content)) == len(content):
        group = list(permutations(range(n)))
        inv = [group.index(tuple(np.argsort(g))) for g in group]
        full = {s: x[:, :, inv] for s, x in result.items()}
        np.testing.assert_allclose(decode(n, full), reference(n), atol=2e-11)
