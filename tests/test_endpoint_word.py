"""Dense and combinatorial checks of the word-side endpoint reductions."""
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np
import pytest

from test_hecke_carrier import (
    _action, _column_path, _column_word, _direct_sum, _display_replace, _shape,
)
from test_hecke_crystal import (
    _inverse_scan, _rsk, _scan_transform, _sign, _transpose, hb, tableaux,
)


def _transpose_word(g):
    p, q = _rsk(g)
    return _inverse_scan(_transpose(p), _transpose(q))


def _evacuate(g):
    return _transpose_word(tuple(len(g)-1-x for x in g))


@pytest.mark.parametrize("n", range(1, 6))
def test_endpoint_conjugated_sign(n):
    _, c = _scan_transform(n, 0)
    w = hb.fourier(n, 0.).T @ c
    words = list(permutations(range(n)))
    actual = w.T @ np.diag([_sign(g) for g in words]) @ w
    expected = np.zeros_like(w)
    for j, g in enumerate(words):
        p, q = _rsk(g)
        phase = (-1)**(sum(p) + sum(_transpose(p))) * _sign(p) * _sign(q)
        expected[words.index(_transpose_word(g)), j] = phase
    np.testing.assert_allclose(actual, expected, atol=2e-12)


@pytest.mark.parametrize("width,height,m", [
    (1, 4, 4), (2, 2, 5), (3, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 0),
])
def test_evacuation_exchange_and_word_replacement(width, height, m):
    rect = _column_path((width,)*height)
    seed = _column_word(rect)
    for g in permutations(range(m)):
        p, q = _rsk(g)
        actual = _evacuate(_direct_sum(seed, _evacuate(g)))
        assert _rsk(actual) == (p + rect, rect + q)
        if max(p, default=0) > height:
            continue
        changed, saved = _display_replace(actual, width, height, m)
        back = _evacuate(changed)
        assert back[:len(seed)] == seed
        restored = _evacuate(tuple(x-len(seed) for x in back[len(seed):]))
        rem = tuple(i for i in range(m) if i not in saved)
        assert _rsk(restored) == (tuple(p[i] for i in saved + rem), q)


def _signed_strip(shape, rows):
    x = [0] + [size-i for i, size in enumerate(shape, 1)]
    weight = prod(1 - 1/(x[j]-x[i]) for k, i in enumerate(rows) for j in rows[k+1:])
    return _sign(rows)*sqrt(weight/factorial(len(rows)))


@pytest.mark.parametrize("width,height,m", [
    (1, 4, 4), (2, 2, 5), (3, 2, 4), (2, 3, 4), (2, 4, 2),
])
def test_quantum_exchange_product_sign_and_support(width, height, m):
    rect = _column_path((width,)*height)
    for lam in hb.shapes(m):
        if len(lam) > height:
            continue
        shape = lam + (0,)*(height-len(lam))
        paths = tableaux(tuple(k+width for k in shape))
        action = _action(_shape(paths[0]), width*height, m)
        for p in tableaux(lam):
            expected = np.zeros(len(paths))
            for i, path in enumerate(paths):
                if path[:m] != p:
                    continue
                groups = [path[k:k+height] for k in range(m, len(path), height)]
                if all(len(set(rows)) == height for rows in groups):
                    expected[i] = prod(_signed_strip(shape, rows) for rows in groups)
            np.testing.assert_allclose(
                action[:, paths.index(rect+p)], expected, atol=2e-12,
            )


def _piles(y):
    tops = []
    groups = []
    ranks = []
    for i, value in enumerate(y):
        k = next((j for j, top in enumerate(tops) if top > value), len(tops))
        if k == len(tops):
            groups.append([])
        groups[k].append(i)
        tops[k:k+1] = [value]
        ranks.append(k+1)
    return groups, tuple(ranks)


def _stable(y, groups, b):
    for left, right in zip(groups, groups[1:]):
        f = [sum(y[i] > y[j] for i in left) for j in right]
        for q, time in enumerate(right):
            p = sum(i < time for i in left)
            if p-q-1 < max(f[j]-j for j in range(max(0, q-b), q+1)):
                return False
    return True


def _batch(y, groups, height, b, offset):
    columns = [[] for _ in range(b)]
    new = list(y)
    for k in range(height):
        pile = groups[k] if k < len(groups) else []
        entries = [offset+j*height+k for j in reversed(range(b))] + [y[i] for i in pile]
        for time, value in zip(pile, entries):
            new[time] = value
        for col, value in zip(columns, reversed(entries[len(pile):]), strict=True):
            col.append(value)
    return tuple(x for col in columns for x in reversed(col)), tuple(new)


@pytest.mark.parametrize("m", range(1, 8))
def test_word_shifts_and_stationarity(m):
    for y in permutations(range(m)):
        groups, ranks = _piles(y)
        width = len(groups)
        height = width + 1  # also test a pile with no times
        p, q = _rsk(y[::-1])
        u, v = _rsk(y)
        cols = _transpose(v)
        assert 0 <= sum(ranks)-sum(cols) <= (width-1)*(width*max(v)-m)
        prefix = ()
        current = y
        original = ranks
        for b in range(1, max(v)+1):
            add, current = _batch(current, _piles(current)[0], height, 1, m+(b-1)*height)
            prefix += add
            after = _piles(current)[1]
            assert all(i >= j >= k for i, j, k in zip(ranks, after, cols, strict=True))
            ranks = after
            rect = _column_path((b,)*height)
            assert _rsk(prefix + current[::-1]) == (p + rect, rect + q)
            assert _stable(y, groups, b) == (original == ranks)
            if original == ranks:
                assert _batch(y, groups, height, b, m) == (prefix, current)
        assert ranks == cols
        if _stable(y, groups, m):
            assert ranks == original
            for k, pile in enumerate(groups, 1):
                assert tuple(y[t] for t in reversed(pile)) == tuple(
                    i for i, j in enumerate(_transpose(u)) if j == k
                )
