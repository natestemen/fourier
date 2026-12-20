"""Check changes of split in physical open grids, without fixing irrep gauges."""

from functools import lru_cache
from itertools import permutations
from math import comb, factorial, sqrt

import numpy as np
import pytest

from experiments.open_round import _grid
from experiments.panel_swap import _chain_basis


def _rows(mask, q, p):
    return tuple(tuple(j for j in range(q) if mask >> (i*q+j) & 1) for i in range(p))


@lru_cache(None)
def _wedge(row):
    norm = sqrt(factorial(len(row)))
    return tuple((w, (-1)**sum(x > y for j, y in enumerate(w) for x in w[:j]) / norm)
                 for w in permutations(row))


@lru_cache(None)
def _shuffle(row, old):
    # Old slots retain relative order. Pending partners all have distinct names.
    return tuple((tuple(x-old for x in w), s*sqrt(factorial(old)))
                 for w, s in _wedge(tuple(range(old))+tuple(j+old for j in row))
                 if [x for x in w if x < old] == list(range(old)))


def _input(labels, q, p, i):
    columns = []
    for path, mask in labels:
        rows = _rows(mask, q, p)
        rev = path[:p+1][::-1]
        base, mid, end = rev[i:i+3]
        spectator = rows[:i] + rows[i+2:], rev[:i+1]+rev[i+2:], path[p:]
        v = _signed_paths(base, mid, end)
        columns.append({(spectator, tuple(max(-1, c) for c in a+b), j): s*t*x
                        for a, s in _shuffle(rows[i], sum(mid)-sum(base))
                        for b, t in _shuffle(rows[i+1], sum(end)-sum(mid))
                        for j, x in enumerate(v) if x})
    return columns


@lru_cache(None)
def _signed_paths(base, mid, end):
    runs = ((sum(mid)-sum(base), -1), (sum(end)-sum(mid), -1))
    chains, expansion = _chain_basis(base, end, runs)
    return expansion[:, chains.index((mid, end))]


def _output(labels, i):
    columns = []
    for path, mask in labels:
        assert not mask
        rev = path[::-1]
        spectator = rev[:i+1] + rev[i+2:]
        v = _signed_paths(*rev[i:i+3])
        columns.append({(spectator, j): x for j, x in enumerate(v) if x})
    return columns


def _overlap(source, target):
    return np.array([[sum(s*y.get(key, 0) for key, s in x.items())
                      for x in source] for y in target])


def _polar(a):
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    return (u * (s > 1e-9)) @ vh


def _squared(L, k, l, e):
    return comb(k, e)*comb(L-l, e)/(comb(l, e)*comb(L-k, e))


def _matrices(v, h, i, k, r=(), s=()):
    size = sum(v[i:i+2])
    runs = v[:i] + (k, size-k) + v[i+2:]
    a, b, g = _grid(runs, h, r, s)
    return _input(a, len(h), len(v), i), _output(b, i), g


@pytest.mark.parametrize("v,h,i", [
    ((2,)*4, (2,)*4, 0), ((2,)*4, (2,)*4, 1), ((2,)*4, (2,)*4, 2),
    ((3, 3), (1,)*6, 0), ((3, 3), (2, 1, 1, 1, 1, 0), 0),
])
def test_naturality_and_pair_spectrum(v, h, i):
    size = len(h)
    k = size//2
    a, b, original = _matrices(v, h, i, k)
    steps = [np.eye(len(a)), np.eye(len(b))]
    for l in range(k+1, size+1):
        if max(h) == 2 and len(v) == 2 and l == size:
            break  # Cannot place the double hit into just one row.
        c, d, g = _matrices(v, h, i, l)
        left, right = _overlap(a, c), _overlap(b, d)
        np.testing.assert_allclose(g @ left, right @ original, atol=1e-12)
        np.testing.assert_allclose(g @ _polar(left), _polar(right) @ original, atol=1e-12)
        spectrum = np.linalg.svd(left, compute_uv=False)**2
        allowed = [_squared(size, k, l, e) for e in range(size-l+1)]
        assert max(min(abs(x-y) for y in allowed) for x in spectrum) < 1e-12
        for j, (base, nxt) in enumerate(((a, c), (b, d))):
            prev = _matrices(v, h, i, l-1)[j]
            steps[j] = _polar(_overlap(prev, nxt)) @ steps[j]
            np.testing.assert_allclose(steps[j], _polar(_overlap(base, nxt)), atol=1e-12)


@pytest.mark.parametrize("v,h,i,r,s", [
    ((2, 2), (2, 2), 0, (2, 1), (2, 1)),
    ((1, 2, 2), (3, 2), 1, (2, 1), (2, 1)),
    ((2, 2, 1), (3, 3), 0, (1, 1), (3,)),
])
def test_old_word_and_internal_matching_interfere(v, h, i, r, s):
    a, b, original = _matrices(v, h, i, 2, r, s)
    for l in (3, 4):
        c, d, g = _matrices(v, h, i, l, r, s)
        left, right = _overlap(a, c), _overlap(b, d)
        np.testing.assert_allclose(g @ left, right @ original, atol=1e-12)
        np.testing.assert_allclose(g @ _polar(left), _polar(right) @ original, atol=1e-12)


def test_threshold_cost_and_minimum_overlap():
    for size in [2, 4, 10, 30, 100, 512, 1024]:
        for t in {1, 2, 3, 7, 16, 32, size//3, size//2-1}:
            if not 0 < t < size//2:
                continue
            r, cost = size//2, 0.
            while r > t:
                d = max(1, r//(4*t))
                lower = 2/3 if r >= 4*t else (r-t)/r
                assert sqrt(_squared(size, size-r, size-r+d, t)) >= lower-1e-14
                cost += 1/lower
                r -= d
            assert r == t
            assert cost <= 16*t*size.bit_length()


def _move(v, h, i, e):
    a, b, _ = _matrices(v, h, i, len(h)//2)
    c, d, _ = _matrices(v, h, i, len(h)-e)
    return _polar(_overlap(a, c)), _polar(_overlap(b, d))


def test_joint_flags_and_uncomputation_on_the_whole_four_by_four_grid():
    v = h = (2,)*4
    original = _grid(v, h, (), ())[2]
    rebuilt = np.zeros_like(original)
    pieces = {}
    for i in (0, 2):
        previous = np.zeros_like(original)
        for e in range(3):
            m, _ = _move(v, h, i, e)
            current = m.T @ m
            for j, (_, mask) in enumerate(_grid(v, h, (), ())[0]):
                rows = _rows(mask, 4, 4)
                c = len(set(rows[i]) & set(rows[i+1]))
                expected = comb(4-2*c, e-c)/comb(4-2*c, 2-c) if e >= c else 0.
                assert abs(current[j, j]-expected) < 1e-12
            pieces[i, e] = current - previous
            previous = current
    ranks = {}
    for u in range(3):
        a, b = _move(v, h, 0, u)
        middle = (4-u, u, 2, 2)
        for t in range(3):
            c, d = _move(middle, h, 2, t)
            adjusted = _grid((4-u, u, 4-t, t), h, (), ())[2]
            proj = pieces[0, u] @ pieces[2, t]
            np.testing.assert_allclose(proj @ proj, proj, atol=1e-12)
            ranks[u, t] = round(np.trace(proj))
            contribution = b.T @ d.T @ adjusted @ c @ a @ proj
            np.testing.assert_allclose(contribution, original @ proj, atol=1e-12)
            rebuilt += contribution
    np.testing.assert_allclose(rebuilt, original, atol=1e-12)
    assert ranks[0, 0] == 1 and ranks[1, 1] >= 4*3 and ranks[2, 2] > 0
    assert sum(ranks.values()) == 90


def test_circulant_obstruction_and_terminal_shape():
    for t in (1, 2, 5):
        basic = np.array([[int((j-i) % 8 in (0, 1, 2, 4)) for j in range(8)]
                          for i in range(8)])
        a = np.kron(basic, np.ones((t, t), dtype=int))
        for rows in (a, a.T):
            assert (rows.sum(axis=1) == 4*t).all()
            assert (rows @ rows.T).min() == t
    v = (2,)*4
    _, end, _ = _grid(v, v, (), ())
    assert any(path[4] == (4, 2, 1, 1) for path, _ in end)
