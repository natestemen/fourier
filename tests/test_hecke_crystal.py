"""Dense checks of the signed RSK endpoint and the one-index construction."""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from math import exp, factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import hecke_barrier as hb  # noqa: E402
from streaming_induction import (  # noqa: E402
    addable_rows, add_row, removable_rows, remove_row, tableaux,
)


@lru_cache(maxsize=None)
def _block(shape, q):
    """Equation (3), including the limiting signed matrix when q is zero."""
    def beta(s):
        return hb.trace_weight(s, np.log(q))

    rows = addable_rows(shape)
    cols = (0,) + removable_rows(shape)
    block = np.zeros((len(rows), len(cols)))
    for i, x in enumerate(rows):
        for j, p in enumerate(cols):
            if q == 0:
                block[i, j] = (1 if not p else -1) * int(x == p + 1)
                continue
            a = sqrt(beta(add_row(shape, x)) / beta(shape))
            if p:
                d = (shape + (0,))[x-1] + 1 - x - (shape[p-1] - p)
                a *= (-1/q if d < 0 else q**(2*d-1))*(1-q*q)/(1-q**(2*abs(d)))
                a *= sqrt(beta(remove_row(shape, p)) / beta(shape))
            block[i, j] = a
    return block


def _scan(path, k, q):
    """Insert the new rank k (zero based) in the old left path."""
    states = {((), 0): 1.}
    shape = ()
    for p in path[:k] + (0,) + path[k:]:
        if p:
            shape = add_row(shape, p)
        updated = defaultdict(float)
        for (out, y), amp in states.items():
            if y != p:
                updated[out + (p,), y] += amp
                continue
            col = ((0,) + removable_rows(shape)).index(p)
            for x, coeff in zip(addable_rows(shape), _block(shape, q)[:, col], strict=True):
                if coeff:
                    updated[out + (x,), x] += amp * coeff
        states = updated
    return states


def _scan_transform(n, q):
    labels = [(p, r) for s in hb.shapes(n) for p in tableaux(s) for r in tableaux(s)]
    mat = np.zeros((factorial(n), factorial(n)))
    for j, g in enumerate(permutations(range(n))):
        states = {((), ()): 1.}
        for m, v in enumerate(g):
            k = sum(a < v for a in g[:m])
            updated = defaultdict(float)
            for (path, rec), amp in states.items():
                for (out, y), coeff in _scan(path, k, q).items():
                    updated[out, rec + (y,)] += amp * coeff
            states = updated
        mat[:, j] = [states.get(label, 0.) for label in labels]
    return labels, mat


def _rsk(g):
    """Row insertion by explicit bumping, independent of the scan."""
    rows, rec = [], []
    for x in g:
        for row in rows:
            j = next((i for i, v in enumerate(row) if v > x), len(row))
            if j == len(row):
                row.append(x)
                break
            row[j], x = x, row[j]
        else:
            rows.append([x])
        rec.append(next(i+1 for i, a in enumerate(rows) if x in a))
    path = [0] * len(g)
    for i, row in enumerate(rows, 1):
        for v in row:
            path[v] = i
    return tuple(path), tuple(rec)


def _inverse_scan(path, rec):
    word = []
    for y in rec[::-1]:
        path = list(path)
        for j in reversed(range(len(path))):
            if path[j] == y:
                y -= 1
                path[j] = y
                if not y:
                    break
        k = path.index(0)
        path.pop(k)
        word.append(k)
    result = []
    for k in reversed(word):
        result = [v + (v >= k) for v in result] + [k]
    return tuple(result)


def _sign(g):
    return (-1)**sum(v > w for i, v in enumerate(g) for w in g[i+1:])


def _transpose(path):
    return tuple(path[:i].count(row) + 1 for i, row in enumerate(path))


def _reading(path):
    return tuple(sorted(range(len(path)), key=lambda i: -path[i]))


@pytest.mark.parametrize("q", [.5, .15, .01])
def test_local_norm(q):
    for n in range(11):
        for shape in hb.shapes(n):
            a = _block(shape, q)
            delta = a - _block(shape, 0)
            np.testing.assert_allclose(a.T @ a, np.eye(len(a)), atol=1e-12)
            assert max(np.linalg.norm(delta, p) for p in (1, np.inf)) <= 8*q


@pytest.mark.parametrize("n", range(1, 6))
def test_exact_scan_matches_generator_products(n):
    t = -.73
    labels, scan = _scan_transform(n, exp(t))
    np.testing.assert_allclose(scan, hb.fourier(n, t), atol=2e-12)
    signs = [_sign(g) for g in permutations(range(n))]
    pos = np.zeros_like(scan)
    for i, (p, r) in enumerate(labels):
        j = labels.index((_transpose(p), _transpose(r)))
        pos[j] = scan[i] * signs * _sign(p) * _sign(r)
    np.testing.assert_allclose(pos, hb.fourier(n, -t), atol=2e-12)


@pytest.mark.parametrize("n", range(1, 7))
def test_signed_rsk_and_inverse(n):
    labels, crystal = _scan_transform(n, 0)
    for j, g in enumerate(permutations(range(n))):
        p, r = _rsk(g)
        assert _inverse_scan(p, r) == g
        assert crystal[labels.index((p, r)), j] == (-1)**(sum(r)-n)
        assert np.count_nonzero(crystal[:, j]) == 1


@pytest.mark.parametrize("n", range(1, 5))
def test_one_index_and_bell_split(n):
    labels, crystal = _scan_transform(n, 0)
    f = hb.fourier(n, 0.)
    w = f.T @ crystal
    group = tuple(permutations(range(n)))
    inverse = [tuple(g.index(i) for i in range(n)) for g in group]
    xy = np.array([[group.index(tuple(x[k] for k in yi)) for yi in inverse] for x in group])
    for shape in hb.shapes(n):
        paths = tableaux(shape)
        ref = _rsk(_reading(paths[0]))[1]
        sign = (-1)**(sum(ref)-n)
        for p in paths:
            seed = sign * w[:, group.index(_reading(p))]
            np.testing.assert_allclose(seed, f[labels.index((p, ref))], atol=1e-14)
            split = w.T @ (seed[xy] / sqrt(len(group))) @ w
            expected = np.zeros_like(split)
            for i in paths:
                j = inverse.index(_reading(i))
                expected[:, j] = sign * crystal[labels.index((p, i))] / sqrt(len(paths))
            np.testing.assert_allclose(split, expected, atol=1e-14)


@pytest.mark.parametrize("m", range(2, 6))
def test_endpoint_tangent_moves_every_position(m):
    # Zero-based versions of the two involutions in section 6.
    g = (0,) + tuple(range(m, 2*m-1)) + tuple(range(1, m)) + (2*m-1,)
    h = tuple(range(m, 2*m)) + tuple(range(m))
    assert all(x != y for x, y in zip(g, h, strict=True))
    for word in (g, h):
        assert tuple(word[i] for i in word) == tuple(range(2*m))
        assert [i for i in range(1, 2*m) if word[i-1] > word[i]] == [m]
    r = (1,)*m + (2,)*(m-1)
    assert _rsk(g) == (r + (1,),)*2
    assert _rsk(h) == (r + (2,),)*2

    # Keep the recording prefix that can reach the target entry.
    q = .01
    target = r + (2,)
    states = {(): 1.}
    for j, v in enumerate(g):
        k = sum(a < v for a in g[:j])
        updated = defaultdict(float)
        for path, amp in states.items():
            for (out, y), coeff in _scan(path, k, q).items():
                if y == target[j]:
                    updated[out] += amp * coeff
        states = updated
    assert (-1)**m * states[target] / q == pytest.approx(-1., abs=1e-3)
