"""Restricted endpoint on a single pair of column readings.

Examples exercise the two value restrictions and bootstrap both physical
carriers without picking the LR gauge that the decoder will encounter.
"""
from collections import defaultdict
from itertools import permutations
from math import factorial

import numpy as np
import pytest

from test_hecke_carrier import (
    _action, _canonicalize, _column_path, _column_word, _direct_sum,
    _display_replace, _shape,
)
from test_hecke_crystal import _inverse_scan, _rsk, _transpose, hb, tableaux
from reversible_rsk import row, unrow


def _standard(w):
    ranks = {v: i for i, v in enumerate(sorted(w))}
    return tuple(ranks[v] for v in w)


def _children(w, cut):
    return tuple(_rsk(_standard(c)) for c in (w[:cut], w[cut:]))


def _legal(w, cut):
    return all(q == _column_path(_shape(p)) if p else q == ()
               for p, q in _children(w, cut))


def _first_column(w):
    top, times, bumped = row(list(enumerate(reversed(w), 1)))
    rest = sorted(x for _, x in bumped)
    rank = {x: i for i, x in enumerate(top+tuple(rest))}
    replacement = tuple((t, rank[x]) for t, x in bumped)
    changed = unrow(tuple(range(len(top))), times, replacement)
    return tuple(x for _, x in reversed(changed)), top


@pytest.mark.parametrize("n", range(1, 8))
def test_column_zero_and_gathered_low_restriction(n):
    for w in permutations(range(n)):
        p, q = _rsk(w)
        first, saved = _first_column(w)
        expect, labels = _canonicalize(p, 1)
        assert saved == labels and _rsk(first) == (expect, q)
        for t in range(1, n+1):
            low = tuple(x for x in w if x < t)
            lp, lq = _rsk(low)
            assert lp == p[:t]
            dest = _column_path(_shape(lp))
            replacement = iter(_inverse_scan(dest, lq))
            changed = tuple(next(replacement) if x < t else x for x in w)
            assert _rsk(changed) == (dest+p[t:], q)


def _fits(shape, cap):
    return len(shape) <= len(cap) and all(x <= y for x, y in zip(shape, cap))


def _complete(w, cut, cap):
    out = []
    start = len(w)
    for word in (w[:cut], w[cut:]):
        p, q = _rsk(_standard(word))
        shape = _shape(p)
        assert _fits(shape, cap)
        assert not p or q == _column_path(shape)
        extra = tuple(i+1 for i, size in enumerate(cap)
                      for _ in range(size-p.count(i+1)))
        values = sorted(word) + list(range(start, start+len(extra)))
        start += len(extra)
        out.extend(values[j] for j in _column_word(p+extra))
    assert _legal(tuple(out), sum(cap))
    assert tuple(x for x in out if x < len(w)) == w
    return tuple(out)


def _check_round(w, cut, b, cap):
    p, q = _rsk(w)
    assert _canonicalize(p, b)[0] == p
    s = sum(i <= b for i in _transpose(p))
    t = len(w)-s
    if not t:
        return w
    h = sum(size >= b for size in cap)
    _complete(w, cut, cap)
    paths = tableaux(_shape(p))
    matrix = _action(_shape(p), s, t)
    rect = _column_path((b,)*h)
    seed = _column_word(rect)
    expected, saved = _canonicalize(p, 2*b)
    v = matrix[:, paths.index(p)]
    changed = np.zeros_like(v)
    for i in np.flatnonzero(abs(v) > 1e-12):
        u = paths[i]
        assert u[:t] == p[s:]
        moved = _inverse_scan(u, q)
        assert _legal(moved, cut)
        low = tuple(x for x in moved if x < t)
        boundary = sum(x < t for x in moved[:cut])
        padded = _direct_sum(seed, low)
        wide = len(seed)+boundary
        full = _complete(padded, wide, cap)
        # Inserted high values leave all low-position data intact.
        assert _rsk(full)[0][:len(padded)] == _rsk(padded)[0]
        target, emitted = _canonicalize(u[:t], b)
        assert tuple(s+x for x in emitted) == saved[s:]
        # Use the literal display on a full representative suffix.
        pair = _rsk(padded)
        after = _inverse_scan(u[:t]+rect, pair[1])
        assert _legal(after, wide)
        replaced, shown = _display_replace(after, b, h, t)
        assert shown == emitted
        assert _rsk(replaced) == (target+rect, pair[1])
        assert _legal(replaced, wide)
        sub = iter(_inverse_scan(target, _rsk(low)[1]))
        back = tuple(next(sub) if x < t else x for x in moved)
        assert _rsk(back) == (target+u[t:], q)
        assert _legal(back, cut)
        changed[paths.index(target+u[t:])] += v[i]
    result = matrix.T @ changed
    np.testing.assert_allclose(result, np.eye(len(paths))[paths.index(expected)],
                               rtol=0., atol=5e-13)
    return _inverse_scan(expected, q)


@pytest.mark.parametrize("n", range(2, 7))
def test_two_readings_fit_after_each_motion(n):
    # Even the tight cap equal to the whole insertion shape suffices.
    for w in permutations(range(n)):
        p, q = _rsk(w)
        cap = _shape(p)
        for cut in range(1, n):
            if not _legal(w, cut):
                continue
            z = _first_column(w)[0]
            b = 1
            while b < cap[0]:
                z = _check_round(z, cut, b, cap)
                b *= 2
            assert _rsk(z) == (_column_path(cap), q)


def _intertwiner(shape):
    """Construct an arbitrary complex U by diagonalizing the physical copy projector."""
    m = sum(shape)
    n = 2*m
    words = list(permutations(range(n)))
    indices = {w: i for i, w in enumerate(words)}
    d = _column_path(shape)
    k = [w for w in words if all(q == d for _, q in _children(w, m))]
    assert len(k) == factorial(n)*len(tableaux(shape))**2//factorial(m)**2
    sides = [(p, q) for a in hb.shapes(m) for p in tableaux(a) for q in tableaux(a)]
    child = hb.fourier(m, 0.).T[:, [sides.index((p, d)) for p in tableaux(shape)]]
    # Projector onto the orbit of the paired seed, on each physical value set.
    block = np.kron(child, child)
    phys = np.zeros((len(words), len(k)))
    sets = sorted(set(tuple(sorted(w[:m])) for w in words))
    size = block.shape[1]
    for j, subset in enumerate(sets):
        rows = [i for i, w in enumerate(words) if tuple(sorted(w[:m])) == subset]
        phys[rows, size*j:size*(j+1)] = block
    fourier = hb.fourier(n, 0.)
    transformed = fourier @ phys
    ids = {_rsk(w): i for i, w in enumerate(k)}
    u = np.zeros_like(phys, dtype=complex)
    offset = 0
    rng = np.random.default_rng(731)
    multiple = False
    for a in hb.shapes(n):
        paths = tableaux(a)
        f = len(paths)
        recordings = [q for q in paths if (paths[0], q) in ids]
        t = transformed[offset:offset+f]
        vals, vecs = np.linalg.eigh(t @ t.T)
        basis = vecs[:, vals > 0.5]
        count = len(recordings)
        assert basis.shape[1] == count
        multiple |= count > 1
        gauge, _ = np.linalg.qr(rng.normal(size=(count, count)) +
                                1j*rng.normal(size=(count, count)))
        for p in paths:
            u[:, [ids[p, q] for q in recordings]] = (
                fourier[offset:offset+f].T @ basis @ gauge)
            offset += f
    assert multiple
    np.testing.assert_allclose(u.conj().T @ u, np.eye(len(k)), atol=5e-14)
    np.testing.assert_allclose(u @ (u.conj().T @ phys), phys, atol=5e-14)
    for i in range(n-1):
        swaps = [indices[tuple(i+1 if x == i else i if x == i+1 else x
                               for x in w)] for w in words]
        action = np.zeros((len(k), len(k)))
        groups = defaultdict(list)
        for p, q in ids:
            groups[q].append(p)
        for q in groups:
            a = _shape(q)
            select = [ids[p, q] for p in tableaux(a)]
            action[np.ix_(select, select)] = hb.young(a, i, 0.)
        np.testing.assert_allclose(u[swaps], u @ action, atol=5e-14)
    return words, ids, u, block


def test_fixed_pair_loads_both_children_in_an_unknown_complex_gauge():
    shape = (2, 1)  # Gamma at scale 2. (3,2,1) occurs twice.
    m = sum(shape)
    words, ids, u, block = _intertwiner(shape)
    pos = {w: i for i, w in enumerate(words)}
    exchange = [pos[tuple((x+m) % (2*m) for x in w)] for w in words]
    initial = [i for i, w in enumerate(words) if max(w[:m]) < m]
    paths = tableaux(shape)
    row_major = (1, 1, 2)
    seed = np.zeros(len(words))
    j = paths.index(row_major)
    seed[initial] = block[:, j*len(paths)+j]

    def load(state, p):
        images = u.conj().T @ state
        changed = np.zeros_like(images)
        for (path, rec), idx in ids.items():
            if path[:m] == row_major:
                changed[ids[p+path[m:], rec]] = images[idx]
            else:
                assert abs(images[idx]) < 1e-13
        return u @ changed

    for i, p in enumerate(paths):
        for j, q in enumerate(paths):
            result = load(load(seed, p)[exchange], q)[exchange]
            goal = np.zeros_like(seed)
            goal[initial] = block[:, i*len(paths)+j]
            np.testing.assert_allclose(result, goal, atol=1e-13)
