"""Independent LR, exchange and dimension checks for rectangle-plus-one."""
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import box_channels as bc  # noqa: E402
import square_recoupling as sr  # noqa: E402


def _lr(a, b, t):
    """Direct LR word recursion, with no complement or two-box shortcut."""
    if len(a) > len(t) or sum(t) != sum(a) + sum(b):
        return 0
    if any(u > v for u, v in zip(a, t)):
        return 0
    a = a + (0,)*(len(t)-len(a))
    cells = [(i, j) for i, n in enumerate(t) for j in range(n-1, a[i]-1, -1)]
    word = {}
    counts = [0]*len(b)

    def visit(k):
        if k == len(cells):
            return 1
        i, j = cells[k]
        n = 0
        for x in range(word.get((i-1, j), -1)+1, word.get((i, j+1), len(b)-1)+1):
            if counts[x] == b[x] or (x and counts[x] == counts[x-1]):
                continue
            word[i, j] = x
            counts[x] += 1
            n += visit(k+1)
            counts[x] -= 1
            del word[i, j]
        return n
    return visit(0)


@pytest.mark.parametrize("p,r", [(1, 3), (2, 1), (2, 4), (3, 2), (3, 3), (4, 2),
                                  (6, 1), (5, 2)])
def test_lr_recursion_and_output_list(p, r):
    a = bc.margin(p, r)
    expected = {t: m for t in sr.shapes(2*sum(a)) if (m := _lr(a, a, t))}
    actual = list(bc.outputs(p, r))
    assert len(actual) == len(expected)
    assert dict(actual) == expected
    for t in sr.shapes(2*sum(a)):
        m = expected.get(t, 0)
        assert bc.multiplicity(p, r, t) == m
        assert abs(bc.flip_trace(p, r, t)) == m % 2
    assert sum(m*m for m in expected.values()) == bc.dimension(p, r)


def test_input_graph_and_binary_copy_labels():
    for p in range(1, 5):
        for r in range(1, 1+4//p):
            a = bc.margin(p, r)
            xs, ys = sr.channels(a, a, a, a)
            assert all(not any(x[4:]) for x in xs)
            assert Counter(x[:4] for x in xs) == Counter(bc.inputs(p, r))
            assert set(ys) == {(t, i, j) for t, m in bc.outputs(p, r)
                               for i, j in product(range(m), repeat=2)}


def _target_flip(a, t):
    cols = []
    ix = sr._cat((), a, t).reshape(sr.dim(a), -1)[0]
    for mat in sr.subduction(a, a, t):
        v = np.zeros(sr.dim(t))
        v[ix] = mat[:, 0]
        cols.append(v)
    frame = np.stack(cols, axis=1)
    d = sum(a)
    swap = tuple(range(d, 2*d)) + tuple(range(d))
    return frame.T @ sr.action((), t, swap) @ frame


@pytest.mark.parametrize("p,r", [(2, 1), (3, 1), (2, 2)])
def test_exchange_involutions_and_odd_sector(p, r):
    a = bc.margin(p, r)
    xs, ys, k = sr.kernel(a, a, a, a)
    index = {x[:4]: i for i, x in enumerate(xs)}
    s1 = [index[u, w, v, z] for u, v, w, z, *_ in xs]
    s2 = [index[z, v, w, u] for u, v, w, z, *_ in xs]
    rows = {y: i for i, y in enumerate(ys)}
    odd = []
    for t, m in bc.outputs(p, r):
        flip = _target_flip(a, t)
        np.testing.assert_allclose(np.trace(flip), bc.flip_trace(p, r, t), atol=1e-12)
        ix = np.array([[rows[t, i, j] for j in range(m)] for i in range(m)])
        block = k[ix]
        np.testing.assert_allclose(block[:, :, s1], block.swapaxes(0, 1), atol=1e-12)
        swapped = np.einsum('ab,bcn,cd->adn', flip, block.swapaxes(0, 1), flip)
        np.testing.assert_allclose(block[:, :, s2], swapped, atol=1e-12)
        if m == 2:
            odd.append(block[0, 1]-block[1, 0])
    b = bc.counts(p, r).double
    assert len(odd) == b == sum(i < j for i, j in enumerate(s1))
    odd = np.array(odd)[:, [i < j for i, j in enumerate(s1)]]
    np.testing.assert_allclose(odd.T @ odd, np.eye(b), atol=1e-12)


def test_large_counts_and_boundaries_without_enumeration():
    for p in (2, 3, 32, 1024):
        r = p+1
        counts = bc.counts(p, r)
        assert counts.double == comb(r+1, 2)*comb(p+r-2, p-2)
        assert counts.single == (r+2)*comb(p+r-1, p-1)
        overflow = (r+1,)*(p+1) + (r-1,)*(p-1)
        assert bc.paths(p, r, overflow) == ((p-1, p-1),)
        assert bc.couples(p, r, (), bc.margin(p, r))
        assert bc.multiplicity(p, r, (2*(p*r+1),)) == 0
    assert bc.dimension(2, 1) == 10
    assert bc.counts(1, 7) == (9, 0)
    with pytest.raises(ValueError):
        bc.counts(0, 1)
