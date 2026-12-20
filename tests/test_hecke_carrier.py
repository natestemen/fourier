"""Check the hidden Young carrier, strip replacement, and coherent padding."""
from functools import lru_cache
from itertools import permutations

import numpy as np
import pytest

from test_hecke_crystal import _inverse_scan, _rsk, _transpose, hb, tableaux


def _column_path(shape):
    return tuple(i+1 for j in range(shape[0])
                 for i, size in enumerate(shape) if j < size)


def _shape(p):
    return tuple(p.count(i+1) for i in range(max(p, default=0)))


def _column_word(p):
    cols = _transpose(p)
    return tuple(sorted(range(len(p)), key=lambda i: (cols[i], -i)))


def _direct_sum(g, h):
    return g + tuple(x+len(g) for x in h)


def _canonicalize(path, width):
    """Reference change on the real insertion tableau (labels are zero-based)."""
    cols = _transpose(path)
    saved = tuple(i for i in sorted(range(len(path)), key=cols.__getitem__) if cols[i] <= width)
    rest = tuple(i for i, col in enumerate(cols) if col > width)
    return tuple(path[i] for i in saved + rest), saved


def _display_replace(g, width, height, m):
    """Work on permutation letters alone. The rectangle records column order."""
    a = width * height
    # By (2), the first a positions list the rectangle in column-reading order.
    saved = tuple(x for j in range(0, a, height) for x in reversed(g[j:j+height]) if x < m)
    remaining = tuple(x for x in range(m) if x not in saved)
    rank = {x: i for i, x in enumerate(saved + remaining)}
    return tuple(rank.get(x, x) for x in g), saved


@lru_cache(maxsize=None)
def _action(shape, a, n):
    """Independent Young representation of the block motion."""
    h = tuple(range(n, n+a)) + tuple(range(n)) + tuple(range(n+a, sum(shape)))
    mat = np.eye(len(tableaux(shape)))
    for i in hb._reduced(h):
        mat = mat @ hb.young(shape, i, 0.)
    return mat


@pytest.mark.parametrize("width,height", [(1, 4), (2, 2), (3, 2), (2, 3), (3, 3)])
def test_rectangle_formula(width, height):
    shape = (width,)*height
    for p in tableaux(shape):
        for q in tableaux(shape):
            g = _inverse_scan(p, q)
            qr = _transpose(q)
            pr = _transpose(p)
            assert all((p[x], pr[x]) == (height+1-q[i], qr[i])
                       for i, x in enumerate(g))


@pytest.mark.parametrize("n,m,width,height", [
    (3, 0, 1, 3), (4, 3, 1, 4), (4, 4, 2, 2), (5, 5, 1, 2), (5, 4, 2, 2),
])
def test_transported_strip_and_opaque_tail(n, m, width, height):
    """Move the carrier, change the literal word, and undo the carrier move."""
    a = width * height
    rect = _column_path((width,) * height)
    seed = _column_word(rect)
    vectors = {}
    nontrivial = False
    for g in permutations(range(m)):
        p, q = _rsk(g)
        if max(p, default=0) > height:
            continue
        dummy = (1,)*(n-m)
        outer = (1,)*(n-a)
        old = rect + p + dummy + outer
        rec = rect + q + dummy + outer
        assert _rsk(_direct_sum(seed, g) + tuple(range(a+m, 2*n))) == (old, rec)
        paths = tableaux(_shape(old))
        move = _action(_shape(old), a, n)
        col = move[:, paths.index(old)]
        target, expected = _canonicalize(p, width)
        changed = np.zeros_like(col)
        opaque = {}
        for j in np.where(np.abs(col) > 1e-10)[0]:
            u = paths[j]
            assert u[:n] == p + dummy
            opaque[u[n:]] = col[j]
            word = _inverse_scan(u, rec)
            assert word[a+n:] == tuple(range(a+n, 2*n))
            new, saved = _display_replace(word, width, height, m)
            assert saved == expected
            left, right = _rsk(new)
            assert right == rec and left == target + dummy + u[n:]
            changed[paths.index(left)] = col[j]
        nontrivial |= len(opaque) > 1
        previous = vectors.setdefault(_shape(p), opaque)
        assert opaque.keys() == previous.keys()
        for suffix, amp in opaque.items():
            assert amp == pytest.approx(previous[suffix], abs=2e-12)
        basis = np.zeros_like(col)
        basis[paths.index(rect + target + dummy + outer)] = 1.
        np.testing.assert_allclose(move.T @ changed, basis, atol=2e-12)
    if (n, m, width, height) == (5, 5, 1, 2):
        assert nontrivial


@pytest.mark.parametrize("n", range(1, 8))
def test_reassemble_subwords_and_erase(n):
    """Simulate the exact per-strip map on every permutation through size 7."""
    for g in permutations(range(n)):
        p, q = _rsk(g)
        word = g
        available = list(range(n))
        emitted = []
        for j in range(n.bit_length()):
            width = 1 << j
            s = len(emitted)
            subword = tuple(x-s for x in word if x >= s)
            left, right = _rsk(subword)
            assert max(left, default=0) <= n // width
            target, saved = _canonicalize(left, width)
            emitted.extend(available[i] for i in saved)
            available = [x for i, x in enumerate(available) if i not in saved]
            replacement = iter(_inverse_scan(target, right))
            word = tuple(x if x < s else s+next(replacement) for x in word)
            assert _rsk(word)[1] == q
        assert emitted == sorted(range(n), key=_transpose(p).__getitem__)
        assert tuple(word.index(i) for i in range(n)) == _column_word(q)
        assert not available
