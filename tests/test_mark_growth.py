"""Both indices on many-mark orbit states, including incoming corner columns."""
from itertools import permutations

import numpy as np
import pytest

from experiments.mark_growth import (
    basis, compressed_fourier, cuts, merge, orbit_key,
    peel, recursive, stream,
)


@pytest.mark.parametrize("m,k", [(n-k, k) for n in range(2, 7)
                                 for k in range(2, min(4, n)+1)])
def test_all_orbit_columns_and_coherent_merge(m, k):
    keys, direct = compressed_fourier(m, k)
    labels, actual = recursive(m, k)
    assert labels == keys
    np.testing.assert_allclose(actual, direct, atol=2e-13)
    _, from_sweeps = recursive(m, k, True)
    np.testing.assert_allclose(from_sweeps, direct, atol=2e-13)
    np.testing.assert_allclose(actual.T @ actual, np.eye(len(keys)), atol=2e-13)
    step = np.column_stack([merge(m, k, b) for b in range(int(not m), k+1)])
    np.testing.assert_allclose(step.T @ step, np.eye(len(keys)), atol=2e-13)
    schedules = set()
    for key in keys:
        size = k-1+sum(key[0][1:])
        path = []
        while len(key[0]) > 1:
            b, key, _ = peel(key)
            path.append(b)
        assert len(path) == size
        schedules.add((tuple(path), key))
    assert len(schedules) == len(keys)


@pytest.mark.parametrize("m,k", [(2, 2), (4, 2), (3, 3), (4, 3), (3, 4), (0, 5)])
def test_new_sources_in_time_cut_graph(m, k):
    for b in range(int(not m), k+1):
        for label in (basis(m, k-1) if b else basis(m-1, k)):
            a = stream(b, label)
            c = cuts(b, label)
            for row in a.keys() | c.keys():
                assert abs(a.get(row, 0)-c.get(row, 0)) < 1e-13


def test_classical_mapping_before_fourier():
    for k in (2, 3, 4):
        n, m = 6, 6-k
        for g in permutations(range(1, n+1)):
            b, child, ordinary = peel(orbit_key(g, m))
            if not b:
                i = g[-1]

                def swap(x):
                    return i if x == m else m if x == i else x

                g = tuple(swap(g[swap(x)-1]) for x in range(1, n+1))
            a = g[-1]
            h = tuple(x - (x > a) for x in g[:-1])
            if not b:
                # The promoted label m is moved to the end of the marked block.
                def rotate(x):
                    return x if x < m else n-1 if x == m else x-1

                new = [0]*(n-1)
                for i, x in enumerate(h, 1):
                    new[rotate(i)-1] = rotate(x)
                h = tuple(new)
            assert orbit_key(h, ordinary) == child


def test_closed_character_support_including_coherence():
    from experiments.word_mark import shapes
    from experiments.word_roof import character_matrix

    def durfee(shape):
        return sum(i <= row for i, row in enumerate(shape, 1))

    for m, k in ((5, 2), (6, 1), (4, 3)):
        keys, mat = compressed_fourier(m, k)
        ordinary = np.array([durfee(mu) for mu, _, _ in basis(m, k)])
        groups = {}
        for j, (lengths, dest, counts) in enumerate(keys):
            c = tuple(i+1 for i in reversed(range(m)) for _ in range(counts[i]))
            groups.setdefault((lengths, dest), {})[c] = j
        for group in groups.values():
            size = sum(next(iter(group)))
            cols = [group[p] for p in shapes(size)]
            q = character_matrix(size) if size else np.ones((1, 1))
            data = mat[:, cols] @ q.T
            for j, nu in enumerate(shapes(size)):
                assert np.linalg.norm(data[ordinary > durfee(nu) + k, j]) < 2e-12


def test_two_marks_select_shorter_path_without_postselection():
    # The right choice is made on orbit labels and reversed by Young action.
    from experiments.streaming_induction import shape_of_word, tableaux, young_generator

    m = 4
    labels = basis(m, 2)
    keys, target = compressed_fourier(m, 2)
    _, circuit = recursive(m, 2)
    switch = np.zeros((len(labels), len(labels)))
    for j, (mu, p, q) in enumerate(labels):
        fixed = tableaux(mu)[0]
        lam = shape_of_word(fixed+p)
        ts = tableaux(lam)
        s = young_generator(lam, m+1)
        for i, (mu2, v, w) in enumerate(labels):
            if mu == mu2 and fixed+v in ts:
                switch[i, j] = s[ts.index(fixed+v), ts.index(fixed+p)] * s[
                    ts.index(fixed+w), ts.index(fixed+q)]
    branches = np.zeros((2, 2, len(labels), len(keys)))
    for j, key in enumerate(keys):
        lengths, perm, counts = key
        b = int(lengths[1] > lengths[0])
        new = (lengths[::-1], perm, counts) if b else key
        assert new[0][1] == min(lengths)
        col = circuit[:, keys.index(new)]
        branches[:, b, :, j] = (switch @ col if b else col)/np.sqrt(2)
    prep = branches.reshape(-1, len(keys))
    desired = np.zeros_like(branches)
    desired[0, :, :, :] = target/np.sqrt(2)
    success = np.zeros_like(branches)
    success[0] = branches[0].mean(axis=0)
    reflected = (branches-2*success).reshape(prep.shape)
    out = 2*prep @ (prep.T @ reflected) - reflected
    np.testing.assert_allclose(out, desired.reshape(prep.shape), atol=2e-13)


def test_two_open_paths_exclude_three_by_three_square():
    """Nonvacuous Durfee cutoff at nine points, including a positive control."""
    from experiments.streaming_induction import shape_of_word
    from experiments.strip_lift import representation, tableaux

    shape = (3, 3, 3)
    paths = tableaux(shape)
    rows = {}
    for i, word in enumerate(paths):
        rows.setdefault(word[-2:], []).append(i)
    # The last box is forced. The two suffixes have different prefix shapes.
    assert len(rows) == 2
    assert len({shape_of_word(w[:-2]) for w in paths}) == 2

    def trace_blocks(lengths, swap, closed_length):
        g = [0]*9
        ptr = 1
        for mark, length in enumerate(lengths, 8):
            head = mark
            for _ in range(length):
                g[head-1] = ptr
                head = ptr
                ptr += 1
            g[head-1] = 17-mark if swap else mark
        if closed_length:
            assert 8-ptr == closed_length
            g[ptr-1:7] = list(range(ptr+1, 8))+[ptr]
        matrix = representation(shape, tuple(g))
        return np.array([np.trace(matrix[np.ix_(a, a)]) for a in rows.values()])

    for cut in range(8):
        for swap in (False, True):
            np.testing.assert_allclose(trace_blocks((cut, 7-cut), swap, 0), 0, atol=2e-13)
    # One extra closed cycle can now reach the third diagonal cell.
    assert np.linalg.norm(trace_blocks((2, 2), False, 3)) > 1e-3
