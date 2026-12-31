"""Check physical cut identities, recording generators and multiplicity two."""

from itertools import permutations

import numpy as np
import pytest

from experiments.merge_copy_transport import (
    canonical_grid, differences, knuth, moved_position, paired_columns,
    read_recording, rotation_legs,
)
from experiments.merge_gauge import rsk
from experiments.square_recoupling import channels
from experiments.streaming_induction import shape_of_word


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_local_recording_algebra(n):
    graphs, seen, descents = {}, {}, {}
    for w in permutations(range(n)):
        p, q = rsk(w)
        assert read_recording(w) == q
        shape = shape_of_word(q)
        graph = graphs.setdefault(shape, {})
        adj = graph.setdefault(q, set())
        desc = tuple(a > b for a, b in zip(w, w[1:]))
        assert descents.setdefault(q, desc) == desc
        for i in range(n-2):
            v = knuth(w, i)
            assert knuth(v, i) == w
            pp, qq = rsk(v)
            assert pp == p
            assert seen.setdefault((q, i), qq) == qq
            adj.add(qq)
    predecessors = set()
    for graph in graphs.values():
        reached = {next(iter(graph))}
        while True:
            new = set.union(*(graph[q] for q in reached)) - reached
            if not new:
                break
            reached.update(new)
        assert reached == set(graph)
        down = frozenset(shape_of_word(q[:-1]) for q in graph)
        assert down not in predecessors
        predecessors.add(down)


@pytest.mark.parametrize("n", [4, 5])
def test_canonical_sweeps_match_both_orderings(n):
    grids = {(x, y): canonical_grid(n, x, y)
             for x in range(1, n) for y in range(1, n)}
    for x, y in grids:
        for defect in differences(grids, x, y, n-1):
            np.testing.assert_allclose(defect, 0., atol=2.e-12)


def test_cut_identity_detects_unmatched_cells():
    n = 4
    grids = {(x, y): canonical_grid(n, x, y, "dense")
             for x in (1, 3) for y in (1, 3)}
    for defect in differences(grids, 1, 1, 3):
        assert np.linalg.norm(defect, 2) > .5


def test_six_letter_coarse_transport_defect():
    ins, outs = channels(*((2, 1),)*4)
    assert len(set(v[:4] for v in ins)) == len(ins)
    assert sum(y.t == (3, 2, 1) for y in outs) == 4
    frame = np.hstack(paired_columns())
    np.testing.assert_allclose(frame.T @ frame, np.eye(64), atol=3.e-13)
    left, right = rotation_legs()
    # U = I + left right^T. Every affected channel has total shape 321.
    assert np.linalg.norm(left, 2) == pytest.approx(np.sqrt(2-np.sqrt(2)))
    np.testing.assert_allclose((left+right).T @ (left+right), np.eye(32),
                               atol=3.e-13)
    out = frame.T @ (frame[:, 0] + left @ (right.T @ frame[:, 0]))
    coeff = out.reshape(2, 2, 16)
    np.testing.assert_allclose(coeff[:, :, 0], np.eye(2)/np.sqrt(2), atol=1.e-13)
    np.testing.assert_allclose(coeff[:, :, 1:], 0., atol=1.e-13)
    group = list(permutations(range(6)))
    index = {w: i for i, w in enumerate(group)}
    diff = left @ right.T
    for i in (0, 1, 3, 4):
        h = list(range(6))
        h[i], h[i+1] = h[i+1], h[i]
        rows = [index[tuple(h[j] for j in w)] for w in group]
        cols = [index[tuple(w[j] for j in h)] for w in group]
        for g in (rows, cols):
            np.testing.assert_allclose(diff[g, :], diff[:, g], atol=3.e-13)


@pytest.mark.parametrize("seed", [1, 5, 11])
def test_general_local_commutator_has_one_moving_star(seed):
    direct, average, stars = moved_position(seed)
    assert np.linalg.norm(direct) > 1.
    np.testing.assert_allclose(direct, average, atol=2.e-14)
    # Project the last three positions to shape (2,1) via the 3-cycle.
    group = list(permutations(range(5)))
    index = {w: i for i, w in enumerate(group)}
    order = [index[w[:2]+w[3:]+(w[2],)] for w in group]
    cycle = np.eye(len(group))[order]
    proj = (2*np.eye(len(group)) - cycle - cycle.T)/3
    for star in stars:
        assert np.linalg.norm(star, 2) == pytest.approx(3.)
        assert np.linalg.norm(star @ proj, 2) == pytest.approx(2.)
