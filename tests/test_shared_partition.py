"""Checks for a time-ordered history with a common free bijection."""
from itertools import combinations, permutations
from math import comb

import numpy as np
import pytest
from scipy.linalg import expm


def family(d, arity, seed):
    rng = np.random.default_rng(seed)
    blocks = {}
    for e in combinations(range(d), arity):
        x = rng.normal(size=(arity, arity))
        h = np.zeros((d, d))
        h[np.ix_(e, e)] = (x-x.T)/(4*arity)
        blocks[e] = h
    return blocks


def inside(order, size, e):
    return len({order.index(a)//size for a in e}) == 1


def packet(local, order, b):
    r = len(next(iter(local)))
    return sum(h for e, h in local.items() if inside(order, b, e))/comb(b-1, r-1)


@pytest.mark.parametrize("arity", [2, 3])
def test_common_and_excess_after_earlier_marks(arity):
    # Free block sizes are 2 and 3. Earlier layers differ on the marks.
    n, b = 8, 4
    free = (3, 4, 5, 6, 7)
    local = family(n, arity, 12)
    current, past, histories = {}, {}, {}
    marker = np.diag([-1., 1., -1., 1., 1., 1., 1., 1.])
    for names in permutations(free):
        x = (0, 1, *names[:2], 2, *names[2:])
        y = (1, 2, *names[:2], 0, *names[2:])
        current[names] = x
        past[names] = expm(.3*packet(local, y, b))
        histories[names] = expm(.6*packet(local, x, b)) @ marker @ past[names]
    full = sum(local.values())/comb(n-1, arity-1)
    residual = sum((full-packet(local, x, b)) @ histories[names]
                   for names, x in current.items())/len(current)
    marked = np.zeros_like(full)
    for names, order in current.items():
        for e, h in local.items():
            if min(e) >= 3:
                continue
            wt = 1/comb(n-1, arity-1)-inside(order, b, e)/comb(b-1, arity-1)
            marked += wt*(h @ histories[names])/len(current)
    a = comb(len(free), arity)/comb(n-1, arity-1)
    b_wt = (comb(2, arity)+comb(3, arity))/comb(b-1, arity-1)
    assert a != b_wt
    common = np.zeros_like(full)
    excess = np.zeros_like(full)
    average = np.mean(list(histories.values()), axis=0)
    for e in combinations(free, arity):
        conditional = np.mean([histories[names] for names, order in current.items()
                               if inside(order, b, e)], axis=0)
        weight = local[e]/comb(len(free), arity)
        common += min(a, b_wt)*weight @ (average-conditional)
        excess += weight @ (max(0, a-b_wt)*average-max(0, b_wt-a)*conditional)
    assert np.linalg.norm(common) > 1e-7
    np.testing.assert_allclose(residual, marked+common+excess, atol=2e-14)


def test_merging_only_untouched_blocks_preserves_time_order():
    # Each of three successive time intervals uses a different generator.
    # The first two packets exchange marks, the last two are untouched.
    n, b = 12, 3
    untouched = np.diag([0.]*6+[1.]*6)
    touched = np.eye(n)-untouched
    insertion = np.diag([-1.]+[1.]*(n-1))
    full = small = whole = backwards = np.eye(n)
    for step, prefix in enumerate([(0, 1, 2, 3, 4, 5), (0, 4, 2, 3, 1, 5),
                                    (3, 4, 2, 0, 1, 5)]):
        order = prefix+tuple(range(6, 12))
        k = packet(family(n, 2, step), order, b)
        full = expm(k) @ insertion @ full
        small = expm(touched @ k @ touched) @ insertion @ small
        whole = expm(untouched @ k @ untouched) @ whole
        backwards = backwards @ expm(untouched @ k @ untouched)
    np.testing.assert_allclose(full, whole @ small, atol=1e-14)
    assert np.linalg.norm(full-backwards @ small) > 1e-5
