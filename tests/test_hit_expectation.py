"""Independent first-moment and last-slot checks for the staircase obstruction."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments.fused_frontier import _initial
from experiments.joint_seed import _reversed
from experiments.open_window import evolve
from experiments.streaming_induction import (removable_rows, remove_row,
                                              tableaux, young_generator)


def _hook_dimension(shape):
    return factorial(sum(shape)) // prod(
        width-j+sum(x > j for x in shape[i+1:])
        for i, width in enumerate(shape) for j in range(width))


def _corner_factor(n):
    return prod(Fraction(2*i+1, 2*i) for i in range(1, n))


@pytest.mark.parametrize("k,t", [(2, 2), (4, 1), (4, 3), (8, 2), (10, 4)])
def test_thick_staircase_hook_ratio(k, t):
    peak = tuple(j*t for j in range(k, 0, -1) for _ in range(t))
    for a in range(1, k+1):
        value = Fraction(sum(peak)*_hook_dimension(remove_row(peak, a*t)),
                         _hook_dimension(peak))
        assert value == t*t*_corner_factor(a)*_corner_factor(k+1-a)


def _word(path):
    return tuple(next(i+1 for i, b in enumerate(right) if i == len(left) or left[i] < b)
                 for left, right in zip(path, path[1:]))


@pytest.mark.parametrize("theta,m", [((), 2), ((1,), 2), ((2, 1), 2),
                                      ((2,), 3), ((2, 1), 3)])
def test_full_observable_by_peak(theta, m):
    margin = (1,)*m
    start = sorted(_initial(margin, margin, theta, theta, True))
    end, matrix = evolve(start, margin, m, 0)
    actual = (matrix * [mask.bit_count() for _, mask in start]) @ matrix.T
    prefix = tableaux(theta)[0]
    for shape in {path[m] for path, _ in end}:
        chosen = [j for j, (path, _) in enumerate(end) if path[m] == shape]
        basis = tableaux(shape)
        left, right = zip(*[(basis.index(prefix+_word(end[j][0][m:][::-1])),
                             basis.index(prefix+_word(end[j][0][:m+1]))) for j in chosen])
        n = sum(shape)
        predicted = np.zeros((len(chosen), len(chosen)))
        for row in removable_rows(shape):
            last = np.diag([float(word[-1] == row) for word in basis])
            total = last.copy()
            for i in range(n-1, n-m, -1):
                swap = young_generator(shape, i)
                last = swap @ last @ swap
                total += last
            denom = n*len(tableaux(remove_row(shape, row)))/len(basis)
            predicted += total[np.ix_(left, left)]*total[np.ix_(right, right)]/denom
        np.testing.assert_allclose(actual[np.ix_(chosen, chosen)], predicted,
                                   atol=3e-13, rtol=0)


@pytest.mark.parametrize("k,t", [(4, 2), (5, 3), (10, 1)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_staircase_last_strip(k, t, sign):
    # Every possible signed last strip. Its entry for plateau a gives
    # the length of a suffix of columns (H) or rows (V).
    for profile in product(range(t+1), repeat=k):
        h = sum(profile)
        if not h:
            continue
        corners = [(k-2*a-1)*t for a in range(k)]
        cells = [c-sign*j for c, l in zip(corners, profile, strict=True)
                 for j in range(l)]
        weights = [prod(1+sign/(x-y) for y in cells if y != x) if x in cells else 0
                   for x in corners]
        assert abs(sum(weights)-h) < 1e-12
        for j, w in enumerate(weights):
            assert w <= t*float(_corner_factor(j+1 if sign < 0 else k-j))+1e-12
            if sign > 0 and h == k*t:
                hook = t*t*_corner_factor(j+1)*_corner_factor(k-j)
                assert abs(t*w/float(hook)-1/(2*j+1)) < 1e-12
        for u in range(1, k+1):
            bottom = sum(weights[-u:])
            if sign > 0:
                assert bottom <= t*u+1e-12
            assert bottom <= 4*sqrt(t*u*h)+1e-12


def test_two_pass_hit_observable():
    """Keep the second peak coherent and test covariance on a nontrivial skew module."""
    m, theta, peak = 3, (2, 1), (3, 2, 1)
    margins = (1,)*m
    start = sorted(_initial(margins, margins, theta, theta, True))
    end, mat = evolve(start, margins, m, 0)
    paths = sorted({z[:m+1] for z, _ in end if z[m] == peak})
    assert len(paths) == 6
    order = [end.index((h+v[-2::-1], 0)) for v in paths for h in paths]
    first = mat[order].T
    weights = {}
    for hits in {mask for _, mask in start}:
        columns = [i for i, (_, mask) in enumerate(start) if mask == hits]
        labels = []
        for i in columns:
            path = start[i][0]
            v = _reversed(path[m::-1], 2, 2)
            h = _reversed(path[m:], 2, 2)
            v = (v[0],)+tuple(b for a, b in zip(v, v[1:]) if a != b)
            h = (h[0],)+tuple(b for a, b in zip(h, h[1:]) if a != b)
            labels.append((h+v[-2::-1], 0))
        n = m-hits.bit_count()
        short = (1,)*n
        sub = sorted(_initial(short, short, (1,), (1,), True)) if n else [(((1,),), 0)]
        out, second = evolve(sub, short, n, 1)
        turned = second[[out.index(c) for c in labels]].T @ first[columns]
        for (_, mask), row in zip(sub, turned, strict=True):
            key = hits.bit_count(), mask.bit_count()
            weights[key] = weights.get(key, 0) + np.outer(row, row)
    np.testing.assert_allclose(sum(weights.values()), np.eye(36), atol=1e-13)

    full = tableaux(peak)
    old = tableaux(theta)[0]
    ids = [full.index(old+_word(p)) for p in paths]
    a, b = [young_generator(peak, i)[np.ix_(ids, ids)] for i in (4, 5)]
    eye = np.eye(6)
    for gram in weights.values():
        for swap in (np.kron(a, eye), np.kron(b, eye), np.kron(eye, a), np.kron(eye, b)):
            np.testing.assert_allclose(gram @ swap, swap @ gram, atol=1e-13)
    # Both one-dimensional sectors occur. A single V run against
    # one H run can emit at most one hit in each of the two passes.
    trivial = (eye+a+b+a@b+b@a+a@b@a)/6
    sign = (eye-a-b+a@b+b@a-a@b@a)/6
    assert np.isclose(trivial.trace(), 1) and np.isclose(sign.trace(), 1)
    for (z1, z2), gram in weights.items():
        if z1 > 1 or z1+z2 > 2:
            np.testing.assert_allclose(gram @ np.kron(sign, trivial), 0, atol=1e-13)


@pytest.mark.parametrize("k,t", [(4, 1), (4, 2), (8, 3)])
def test_no_internal_tight_cut(k, t):
    q = k*t
    theta = tuple(j*t for j in range(k-1, 0, -1) for _ in range(t))
    for a in range(1, 2*t):
        for b in range(q+1):
            cap = (q+a,)*b + theta
            max_area = sum(min(y, a+(theta[i] if i < len(theta) else 0))
                           for i, y in enumerate(cap))
            slack = max_area-sum(theta)-a*q//2+t*q-min(t, b)*q
            assert slack >= min(a, 2*t-a)*q//2 > 0


@pytest.mark.parametrize("passes", [1, 2])
def test_mixed_sign_matching_orbits(passes):
    """For two runs of length two on each axis, enumerate all labeled outputs."""
    # Two negative V runs. The first H run is positive, the second negative.
    reps = {}
    for size in range(5):
        for left in combinations(range(4), size):
            for right in permutations(range(4), size):
                for colors in product(range(passes), repeat=size):
                    edges = tuple(zip(left, right, colors, strict=True))
                    counts = [0]*(4*passes)
                    for i, j, c in edges:
                        counts[4*c+2*(i//2)+j//2] += 1
                    key = tuple(counts)
                    if key in reps:
                        assert edges in reps[key]
                        continue
                    orbit = {}
                    for flips in product((0, 1), repeat=4):
                        moved = tuple(sorted((i ^ flips[i//2], j ^ flips[2+j//2], c)
                                             for i, j, c in edges))
                        parity = flips[0]+flips[1]+flips[3]
                        # At the representative, the unmatched slots themselves
                        # carry the strip character. Include their action.
                        for axis in (0, 1, 3):
                            if not any(e[axis//2]//2 == axis % 2 for e in edges):
                                parity += flips[axis]
                        orbit.setdefault(moved, set()).add(parity % 2)
                    compatible = all(len(values) == 1 for values in orbit.values())
                    assert compatible == (max(key[::2]) <= 1)
                    reps[key] = orbit
    assert len(reps) <= comb(4+4*passes, 4)
    assert any(max(key[1::2]) == 2 and max(key[::2]) == 1 for key in reps)
