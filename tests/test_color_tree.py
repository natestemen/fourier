"""Canonical output minors in the actual mixed-strip grid."""

from functools import lru_cache
from math import sqrt

import numpy as np
import pytest

from experiments.color_kernel import paths
from experiments.double_pieri import cell
from experiments.joint_seed import _reversed
from experiments.streaming_induction import added_row
from experiments.young_subgroup_extension import lr_count


def _stairs(k, t):
    return tuple(j*t for j in range(k, 0, -1) for _ in range(t))


def _pivot(word, k, t):
    records, amplitude = [], 1.
    for h in range(k, 0, -1):
        for _ in range(t):
            hits, old = [], [word[0][1:]]
            for a, f in zip(word, word[1:]):
                r = added_row(a, f)
                hits.append(int(r == 1))
                if r > 1:
                    d = f[0]-f[r-1]+r
                    amplitude *= -sqrt((d-1)/d)
                    old.append(f[1:])
            assert sum(hits) == t
            records.append(tuple(reversed(hits)))
            word = tuple(old)
        if h > 1:
            word = _reversed(word, (h-1)*t, (h-1)*t)
    assert word == ((),)
    return tuple(records), amplitude


@lru_cache(maxsize=16384)
def _amplitude(old, new, before, after, hit):
    if hit and old != new:
        return 0.
    return dict(cell(old, new, before, hit, -1, 1)).get(after, 0.)


@lru_cache(maxsize=128)
def _strip_matrix(anchor, peak, record):
    """Sum over every surviving singleton word at fixed hit positions."""
    outs = paths(anchor[1:], peak[1:])
    ins = paths(anchor, peak)
    matrix = np.zeros((len(outs), len(ins)))
    for i, p in enumerate(outs):
        expanded, pos = [p[0]], 0
        for hit in reversed(record):
            pos += 1-hit
            expanded.append(p[pos])
        for j, q in enumerate(ins):
            value = 1.
            for a, b, u, v, hit in zip(expanded, expanded[1:], q, q[1:], reversed(record)):
                value *= _amplitude(a, b, u, v, hit)
                if value == 0:
                    break
            matrix[i, j] = value
    return matrix


def _output_row(record, k, t):
    row = np.ones(1)
    for h in range(1, k+1):
        anchor, peak = _stairs(h-1, t), _stairs(h, t)
        if h > 1:
            next_words = paths(_stairs(h-2, t), anchor)
            order = [next_words.index(_reversed(p, (h-1)*t, (h-1)*t))
                     for p in paths(anchor[t:], peak[t:])]
            row = row[order]
        for j in reversed(range(t)):
            hits = record[(k-h)*t+j]
            row = row @ _strip_matrix(anchor[j:], peak[j:], hits)
    return row


@pytest.mark.parametrize("k,t", [(4, 1), (2, 2), (1, 3)])
def test_selected_output_minor(k, t):
    source = paths(_stairs(k-1, t), _stairs(k, t))
    pivots = sorted((*_pivot(p, k, t), i) for i, p in enumerate(source))
    labels, diag, order = zip(*pivots)
    assert len(set(labels)) == len(source)
    block = np.stack([_output_row(z, k, t) for z in labels])[:, order]
    np.testing.assert_allclose(np.triu(block), np.diag(diag), atol=2e-13, rtol=0)
    if k > 1:
        assert np.linalg.norm(np.tril(block, -1)) > 0.1


@pytest.mark.parametrize("k,t", [(8, 1), (16, 1), (8, 2)])
def test_far_middle_label(k, t):
    q, m = k*t, k*t*t
    top = (q//2,)*t
    far = (3*q//8,)*t+(q//8,)*t
    target = (q//2,)*(2*t)
    stairs = _stairs(k//2-1, t), _stairs(k//2, t)
    assert lr_count(stairs[0], top, stairs[1]) == 1
    for shape in (far, top):
        assert lr_count(shape, shape, target) == 1
        padded = shape+(0,)*(2*t-len(shape))
        assert sum(abs(x-q//4) for x in padded) == (m//4 if shape == far else m//2)
    smaller = lr_count(_stairs(k//4-1, t), (q//8,)*(2*t), _stairs(k//4, t))
    assert lr_count(stairs[0], far, stairs[1]) >= smaller > 0
