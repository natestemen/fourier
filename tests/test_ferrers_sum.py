"""Collective whole-word rotations and the two simultaneous cuts."""
import numpy as np
import pytest

from experiments import ferrers_hits as fh
from experiments import ferrers_sum as fs


@pytest.mark.parametrize("hist", [(2,), (1, 1), (2, 1), (1, 1, 1)])
def test_whole_word_rotation(hist):
    n = sum(hist)+1
    m = 2*n
    d, sectors, bounds = fs.deletion(hist, m)
    val = np.linalg.eigvalsh(d@d.T)
    assert val[0] >= m-n+1-1.e-10 and val[-1] <= m+n-1+1.e-10
    w = fs.rotate(d, bounds)
    np.testing.assert_allclose(w.T@w, np.eye(len(w)), atol=2.e-13)
    for row in fs.addable_rows(hist):
        alpha = fs.add_row(hist, row)
        r = row-1
        start, stop = bounds[r:r+2]
        assert len(sectors[r]) == stop-start
        hw = fh.visible(alpha)
        z = w[:, start:stop]@hw
        theta = m+alpha[r]-r-1
        np.testing.assert_allclose(d.T@(d@z), theta*z, atol=1.e-12)
        fixed = fs.rotate(d, bounds, fixed=(r, alpha+(0,)*(m-len(alpha))))
        np.testing.assert_allclose(fixed[:, start:stop]@hw, z, atol=2.e-13)


@pytest.mark.parametrize("n", range(2, 6))
def test_cut_and_singleton_in_ambient_space(n):
    values, positions = range(1, n, 2), range(n//2)
    y = fh.hybrid_code(n)
    both, one = fs.cuts(n, values, positions)
    np.testing.assert_allclose(both@y, y*fh.hit_counts(n, values, positions)/n, atol=2.e-13)
    np.testing.assert_allclose(one@y, y*fh.hit_counts(n, [n-1], positions), atol=2.e-13)


@pytest.mark.parametrize("n", [2, 3])
def test_controlled_extension_leaks(n):
    values, positions = [1], [0]
    y = fh.hybrid_code(n)
    both, one = fs.cuts(n, values, positions, controlled=True)
    for lift, counts in ((one, fh.hit_counts(n, [n-1], positions)),
                         (both, fh.hit_counts(n, values, positions)/n)):
        np.testing.assert_allclose(y.T@lift@y, np.diag(counts), atol=2.e-13)
        assert np.linalg.norm(lift@y-y*counts) > 1.e-3


@pytest.mark.parametrize("n", range(2, 6))
def test_fixed_slot_inverse(n):
    for sh in map(tuple, fs.partitions(n)):
        hist = fh.transpose(sh)
        append, boundary = fs.append_last(hist)
        full = fh.visible(sh, column=True)
        word_signs = np.array([fh.sign(t) for t in fh.words(hist)])
        for i, j in fh.turns(sh):
            mu = fh.remove_row(sh, i+1)
            residual_signs = np.array([fh.sign(t) for t in fh.words(fh.transpose(mu))])
            residual = fh.visible(mu, column=True)*residual_signs[:, None]
            branch = append[:, boundary[j]:boundary[j+1]]@residual
            expected = [fs.tableaux(sh).index(p+(i+1,)) for p in fs.tableaux(mu)]
            signs = word_signs*(-1)**sum(hist[j+1:])
            np.testing.assert_allclose(branch*signs[:, None], full[:, expected], atol=2.e-13)


@pytest.mark.parametrize("n", range(2, 6))
def test_in_place_address_change(n):
    from itertools import permutations

    left, right = fs.expose_edges(n)
    tail = fh.hybrid_code(n-1)
    rank = {g: i for i, g in enumerate(permutations(range(n-1)))}
    expected = np.zeros_like(left)
    for col, g in enumerate(permutations(range(n))):
        for u, v in enumerate(g):
            h = tuple(x-(x > v) for x in g if x != v)
            expected[v, u, :, col] = tail[:, rank[h]]
    np.testing.assert_allclose(left, expected, atol=2.e-13)
    np.testing.assert_allclose(right, expected, atol=2.e-13)


@pytest.mark.parametrize("n", range(2, 6))
def test_two_physical_words_without_display_induction(n):
    from itertools import permutations

    actual = fs.expose_words(n)
    expected = np.zeros_like(actual)
    prefix = fh.code(n-1).toarray()
    rank = {g: k for k, g in enumerate(permutations(range(n-1)))}
    for col, g in enumerate(permutations(range(n))):
        for side, slot in enumerate((g.index(n-1), n-1)):
            v = g[slot]
            residual = tuple(x-(x > v) for x in g if x != v)
            expected[side, slot if side == 0 else v, :, col] = prefix[:, rank[residual]]
    np.testing.assert_allclose(actual, expected, atol=3.e-13)
