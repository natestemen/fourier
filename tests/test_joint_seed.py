"""Compare the joint recursion with full signed grids, including all zeros."""
from itertools import product
from math import comb

import numpy as np
import pytest

from experiments.collective_reset import _columns, _inverse, _twist
from experiments.fused_frontier import _initial
from experiments.joint_seed import (_paths, _reversed, direct, highest,
                                    hole_path, hole_table, horizontal_pair_phase, joint)
from experiments.open_window import complement, evolve
from experiments.signed_tile import _upper
from experiments.young_subgroup_extension import lr_count


@pytest.mark.parametrize("mu,v,h", [
    ((1,), (1,), (1,)),
    ((2, 1), (1, 1), (1, 1)),
    ((2, 1), (2, 1), (1, 2)),
    ((2, 1), (2,), (2,)),
    ((2, 1), (0, 1), (1, 0)),
    ((2, 1), (0,), (0,)),
    ((2, 2, 1), (1, 1), (2,)),
    ((3, 2), (1,), (1,)),
    ((3, 2, 1), (2,), (1, 1)),
    ((3, 2, 1), (1, 1), (1, 1)),
])
def test_joint_all_columns(mu, v, h):
    start = sorted(_initial(v, h, mu, mu, True))
    end, _ = evolve(start, v, len(h), 1)
    assert end
    for path, mask in end:
        assert mask == 0
        u, w = path[len(h):][::-1], path[:len(h)+1]
        actual = joint(u, w)
        expected = direct(u, w)
        keys = actual.keys() | expected.keys()
        np.testing.assert_allclose([actual.get(k, 0) for k in keys],
                                   [expected.get(k, 0) for k in keys], atol=3e-13, rtol=0)


def test_anchors_decrease_and_old_degree_never_increases():
    for shape in product(range(5), repeat=4):
        if sorted(shape, reverse=True) != list(shape):
            continue
        mu = tuple(x for x in shape if x)
        initial = len(set(mu))
        for remaining in range(initial-1, -1, -1):
            a, r = mu[0], len(mu)
            nu = complement(mu, a, r)
            assert len(set(nu)) == remaining
            for path, hits in _initial((1, 1), (1, 1), mu, mu, True):
                v, h = _reversed(path[2::-1], a, r), _reversed(path[2:], a, r)
                assert v[0] == h[0] == nu
                assert v[-1] == h[-1]
                assert sum(v[-1])-sum(nu) == 2-hits.bit_count()
            mu = nu
        assert not mu


@pytest.mark.parametrize("outer", [(2, 1), (3, 2, 1), (4, 3, 1), (3, 3, 2)])
def test_transpose_pair_needs_only_shapes(outer):
    rank = len(outer)
    seen = set()
    for path in _paths(outer, 5):
        tail = path[2:]
        dual = _reversed(tail, outer[0], rank)
        first = _twist(highest(tail[0], rank)+tail[1:], False)
        second = _twist(highest(dual[0], rank)+dual[1:], False)
        assert first*second == horizontal_pair_phase(tail[0], outer)
        seen.add(first)
    assert len(seen) == 2


@pytest.mark.parametrize("theta,rank,t", [
    ((2, 1), 3, 1), ((1,), 2, 2), ((2,), 2, 1), ((1, 1), 2, 1),
])
def test_determinant_reference(theta, rank, t):
    """Moving full strips to the front preserves the entire opposite index."""
    base = theta+(0,)*(rank-len(theta))
    full = tuple(tuple(x+i for x in base) for i in range(1, t+1))
    source = _columns(theta, theta[0])+full
    target = _columns(full[-1], theta[0]+t)
    cols = rank+1
    offset = theta[0]*cols
    for h in _paths(full[-1], cols):
        expected = dict(_inverse(target, h))
        moved = {(m >> offset) | ((m & ((1 << offset)-1)) << (t*cols)): w
                 for m, w in _inverse(source, h)}
        assert moved.keys() == expected.keys()
        np.testing.assert_allclose([moved[k] for k in expected], list(expected.values()),
                                   atol=3e-13, rtol=0)


@pytest.mark.parametrize("k,t", [(4, 1), (4, 2), (4, 3), (8, 1), (12, 1)])
def test_determinant_staircase_carrier(k, t):
    rank = k*t
    peak = tuple(j*t for j in range(k, 0, -1) for _ in range(t))
    anchor = peak[t:]
    assert tuple(x+t for x in anchor+(0,)*t) == peak
    beta = (2*t,)*(rank//2)
    copies = lr_count(anchor, beta, peak)
    assert copies >= comb(2*t, t)**(k//4)
    if k == 4:
        assert copies == comb(2*t, t)
    near_full = (2*t,)*t+(t,)*(rank-2*t)
    assert lr_count(anchor, near_full, peak) >= comb(t+k//2-1, k//2-1)
    heights2 = [sum(n > j for n in near_full) for j in range(2*t)]
    assert sum(min(r, rank-r) for r in heights2) == 2*t*t
    # Direct column heights, independent of the staircase formula.
    heights = [sum(b <= j < a for a, b in zip(peak, anchor+(0,)*t, strict=True))
               for j in range(rank)]
    assert heights == [t]*rank
    assert sum(beta)-(k//4)*beta[0]*max(heights) == sum(beta)//2


@pytest.mark.parametrize("theta,width,q,margins", [
    ((), 0, 3, (2, 2)), ((2, 1), 2, 3, (2, 2)), ((1,), 2, 3, (3, 2, 1)),
    ((2, 1), 2, 4, (3, 2)), ((2, 1, 1), 3, 3, (2, 0, 3)),
])
def test_dense_leg_as_holes(theta, width, q, margins):
    paths = [(theta,)]
    for size in margins:
        paths = [p+(s,) for p in paths for s in _upper(p[-1], size, -1)
                 if len(s) <= q]
    assert paths
    for v in paths:
        dual, sign = hole_path(v, width, q)
        assert hole_path(dual, width, q) == (v, sign)
        assert sum(dual[-1])-sum(dual[0]) == sum(q-j for j in margins)
        def seed(path):
            return dict(_inverse(_columns(path[0], width)+path[1:], highest(path[-1], q)))
        expected = seed(dual)
        actual = {hole_table(bits, width, q, len(margins)): sign*x
                  for bits, x in seed(v).items()}
        assert expected.keys() == actual.keys()
        np.testing.assert_allclose([actual[i] for i in expected], list(expected.values()),
                                   atol=3e-13, rtol=0)


@pytest.mark.parametrize("k", range(2, 9))
def test_exact_one_box_survivor(k):
    """At most one independent amplitude can leave at each one-box pass."""
    mu = tuple(range(k, 0, -1))
    survivor = None
    previous_outputs = None
    for remaining in range(k, 0, -1):
        a, r = mu[0], len(mu)
        inputs = sorted(_initial((1,), (1,), mu, mu, True))
        outputs, matrix = evolve(inputs, (1,), 1, 0)
        assert matrix.shape == (remaining+1, remaining+1)
        if survivor is None:
            survivor = np.eye(remaining+1)
        else:
            survivor = survivor[[previous_outputs.index(y) for y in outputs]]
        alive = [i for i, (_, mask) in enumerate(inputs) if not mask]
        survivor = matrix.T[alive] @ survivor
        np.testing.assert_allclose(survivor @ survivor.T, np.eye(remaining),
                                   atol=2e-13, rtol=0)
        previous_outputs = [(_reversed(inputs[i][0], a, r), 0) for i in alive]
        mu = complement(mu, a, r)
    assert survivor.shape == (1, k+1)


@pytest.mark.parametrize("k,t,h", [(2, 2, 1), (3, 2, 1), (4, 1, 2), (4, 2, 1)])
def test_thick_staircase_no_hits(k, t, h):
    """Construct a surviving vector by running the no-hit steps backwards."""
    def stairs(j):
        return tuple(t*i for i in range(j, 0, -1) for _ in range(t))

    target = stairs(k//2)
    # The first h plateaux each gain a t by t square. On H add one
    # whole row in each square at a time, on V add one column.
    v = tuple(tuple(n+i*(j < h*t) for j, n in enumerate(target))
              for i in range(t+1))
    w = tuple(tuple(n+t*(j < h*t and j % t < i) for j, n in enumerate(target))
              for i in range(t+1))
    state = {(w+v[-2::-1], 0): 1.}
    for j in range(k//2+1, k+1):
        mu = stairs(j)
        old = {}
        for (path, mask), x in state.items():
            assert mask == 0 and len(path[t]) <= j*t and path[t][0] <= j*t
            a = _reversed(path[t:][::-1], j*t, j*t)
            b = _reversed(path[:t+1], j*t, j*t)
            assert a[-1] == b[-1] == mu and a[0] == b[0]
            assert sum(mu)-sum(a[0]) == h*t*t
            old[a[::-1]+b[1:], 0] = x
        # Use the actual signed forward cells only on the supported columns.
        out, mat = evolve(list(old), (h*t,)*t, t, 2)
        values = mat @ np.array(list(old.values()))
        np.testing.assert_allclose(values @ values, 1., atol=1e-12, rtol=0)
        state = {c: x for c, x in zip(out, values, strict=True) if abs(x) > 1e-14}
