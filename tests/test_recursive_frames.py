"""A shared hit transform and two independent induction maps for incoming frames."""

from functools import lru_cache
from itertools import product
from math import comb, prod, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from open_round import _grid  # noqa: E402
from pieri_stream import transpose  # noqa: E402
import square_recoupling as sr  # noqa: E402


def _placement(lengths, pending):
    """Old slots first, hits reversed within each run and across runs."""
    old, hits = [], []
    for n, t in zip(lengths, pending, strict=True):
        j = len(old)+len(hits)
        old.extend(range(j, j+n-t))
        hits.extend(range(j+n-t, j+n))
    return tuple(old), tuple(reversed(hits))


@lru_cache(5000)
def _half(outer, kap, lengths, pending, sign, alpha, xi, omega, u, p, index):
    old = tuple(t-z for t, z in zip(lengths, pending, strict=True))
    a, b = _placement(lengths, pending)
    size = prod(comb(t, z) for t, z in zip(lengths, pending, strict=True))
    coeff = sqrt(size*sr.dim(alpha)/(comb(sum(lengths), sum(pending))*sr.dim(xi)*sr.dim(omega)))
    seed = sr._signed((), alpha, lengths, sign)[index]
    tmp = sr.action((), alpha, a+b).T @ seed
    m = tmp[sr._cat((), xi, alpha)].reshape(sr.dim(xi), -1)
    m = sr.subduction(kap, xi, outer)[u] @ m @ sr.subduction(xi, omega, alpha)[p]
    return {(x, y): coeff * (vx @ m @ vy)
            for x, vx in sr._signed(kap, outer, old, sign).items()
            for y, vy in sr._signed((), omega, pending[::-1], sign).items()}


@pytest.mark.parametrize("outer,kap,lengths,z,om,sign", [
    ((2, 1), (1,), (2, 1), 1, (1,), -1),
    ((3, 2, 1), (2, 1), (1, 1, 1), 0, (), 1),
    ((2, 1), (2, 1), (1, 1, 1), 3, (2, 1), -1),
    ((2, 1), (2, 1), (1, 1, 1), 3, (2, 1), 1),
    ((2, 1), (), (2, 2, 2), 3, (2, 1), 1),
    ((2, 1), (), (2, 2, 2), 3, (2, 1), -1),
])
def test_half_is_unitary_with_outer_multiplicities(outer, kap, lengths, z, om, sign):
    columns = []
    masks = [w for w in product(*(range(t+1) for t in lengths)) if sum(w) == z]
    for alpha in sr.shapes(sum(lengths)):
        for index in sr._signed((), alpha, lengths, sign):
            for xi in sr.shapes(sum(lengths)-z):
                for u in range(len(sr.subduction(kap, xi, outer))):
                    for p in range(len(sr.subduction(xi, om, alpha))):
                        col = {(w, x, y): value for w in masks
                               for (x, y), value in _half(outer, kap, lengths, w, sign, alpha,
                                                          xi, om, u, p, index).items()}
                        columns.append(list(col.values()))
    a = np.array(columns)
    assert a.shape[0] == a.shape[1] > 0
    np.testing.assert_allclose(a.T @ a, np.eye(a.shape[1]), atol=1e-12)


def _reversed(mask, n):
    return sum((mask >> j & 1) << (n-j-1) for j in range(n))


def _recompose(r, s, v, h, label, alpha, beta, left, right, inp):
    kap, xi, eta, om, u, w, p, q = inp
    path, mask = label
    if path[len(v)] != kap:
        return 0.
    (a, _), (c, _) = sr._placements(v, h, mask)
    rv = tuple(t-h for t, h in zip(v, a, strict=True))
    rh = tuple(t-h for t, h in zip(h, c, strict=True))
    x = _half(r, kap, v, rv, -1, alpha, xi, om, u, p, left)
    y = _half(s, kap, h, rh, +1, beta, eta, om, w, q, right)
    src, dst, mat = _grid(rv[::-1], rh[::-1], (), ())
    col = next(i for i, (_, t) in enumerate(src) if t == _reversed(mask, len(v)*len(h)))
    total = 0.
    for l, (target, _) in enumerate(dst):
        if target[len(h)] != om:
            continue
        dx = x[path[:len(v)][::-1], target[len(h):-1][::-1]]
        dy = y[path[len(v)+1:], target[1:len(h)+1]]
        total += dx*dy*mat[l, col]
    return total


@pytest.mark.parametrize("r,s,v,h", [
    ((2, 1), (2, 1), (2, 1), (1, 2)),
    ((2, 1), (2, 1), (2, 1, 1), (1, 2, 1)),
    ((1,), (2,), (2, 1), (1, 1, 2)),
    ((2, 2), (2, 2), (2, 2), (2, 2)),
])
def test_all_input_columns(r, s, v, h):
    start = _grid(v, h, r, s)[0]
    count = 0
    for alpha, beta in product(sr.shapes(sum(v)), sr.shapes(sum(h))):
        for left, l in sr._signed((), alpha, v, -1).items():
            for right, b in sr._signed((), beta, h, 1).items():
                inputs = sr.channels(r, s, alpha, beta)[0]
                count += len(inputs)
                for label in start:
                    expected = sr._input_frame(r, s, v, h, label, alpha, beta, l, b, inputs)
                    actual = [_recompose(r, s, v, h, label, alpha, beta, left, right, inp)
                              for inp in inputs]
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert count == len(start)


def _parity(seq):
    return (-1)**sum(y > x for i, x in enumerate(seq) for y in seq[:i])


def _gauge(chain):
    items = []
    a = ()
    for shape in chain:
        items += sorted((c-r, r) for r, k in enumerate(shape, 1)
                        for c in range(1+(a[r-1] if r <= len(a) else 0), k+1))
        a = shape
    return _parity(items)


def _det_half(width, height, kap, sign, x, y, pending, seed):
    if sign < 0:
        width, height = height, width
        shape = transpose(kap)
        old, hits = tuple(map(transpose, x)), tuple(map(transpose, y))
    else:
        shape, old, hits = kap, x, y
    if old != tuple((width,)*i+tau for i, tau in enumerate(reversed(((),)+hits[:-1]), 1)):
        return 0.
    r = shape + (0,)*(height-len(shape))
    size = prod((r[i]-r[j]+j-i)/(j-i) for j in range(height) for i in range(j))
    coeff = (-1)**sum(j*z for j, z in enumerate(pending))
    if sign < 0:
        a, b = _placement((width,)*height, pending)
        coeff *= _parity(b+a)*_gauge(y+x)*_gauge(seed)
    return coeff/sqrt(size)


@pytest.mark.parametrize("width,height", [(1, 1), (2, 2), (3, 3), (2, 3), (4, 2)])
def test_rectangular_complementary_patterns_and_phase(width, height):
    outer = (width,)*height
    for z in range(width*height+1):
        for kap in sr.shapes(z):
            if not sr.contains(outer, kap):
                continue
            xi = tuple(width-x for x in reversed(kap+(0,)*(height-len(kap))) if x < width)
            for sign in (-1, 1):
                lengths = outer if sign > 0 else transpose(outer)
                seed, = sr._signed((), outer, lengths, sign)
                values = []
                for pending in product(*(range(t+1) for t in lengths)):
                    if sum(pending) != z:
                        continue
                    half = _half(outer, kap, lengths, pending, sign, outer, xi, kap, 0, 0, seed)
                    for (x, y), value in half.items():
                        pred = _det_half(width, height, kap, sign, x, y, pending, seed)
                        assert abs(abs(value)-abs(pred)) < 1e-12
                        if pred:
                            values.append(value/pred)
                # The two half phases are the same and cancel in the tensor product.
                if sign < 0:
                    common = values[0]
                np.testing.assert_allclose(values, common, atol=1e-12)


def _word(chain):
    return tuple(next(i for i, (a, b) in enumerate(zip(y+(0,), x), 1) if a != b)
                 for x, y in zip(chain, ((),)+chain[:-1], strict=True))


def _induction(xi, omega, alpha, pending, copy):
    # The second child is ranked by decreasing image, as in _placement.
    lengths = (1,)*len(pending)
    result = np.zeros((sr.dim(alpha), sr.dim(xi)*sr.dim(omega)))
    for seed in sr._signed((), alpha, lengths, +1):
        vals = _half(xi, (), lengths, pending, +1, alpha, xi, omega, 0, copy, seed)
        for (x, y), value in vals.items():
            a = _word(tuple(t for t, bit in zip(x, pending, strict=True) if not bit))
            b = _word(tuple(t for t, bit in zip(y, pending[::-1], strict=True) if bit))
            j = sr.words((), xi).index(a)*sr.dim(omega)+sr.words((), omega).index(b)
            result[sr.words((), alpha).index(_word(seed)), j] = value
    return result


def _suffix(xi, omega, alpha, copy):
    lengths = (1,)*sum(omega)
    result = np.zeros((sr.dim(alpha), sr.dim(xi)*sr.dim(omega)))
    for seed in sr._signed((), omega, lengths, +1):
        vals = _half(alpha, xi, lengths, (0,)*len(lengths), +1, omega,
                     omega, (), copy, 0, seed)
        for (x, _), value in vals.items():
            suffix = _word((xi,)+x)[1:]
            for r, w in enumerate(sr.words((), xi)):
                j = r*sr.dim(omega)+sr.words((), omega).index(_word(seed))
                result[sr.words((), alpha).index(w+suffix), j] = value
    return result


@pytest.mark.parametrize("perm", [
    (0, 1), (2, 0, 1), (2, 0, 3, 1), (3, 0, 4, 1, 2),
    (4, 2, 1, 3, 0, 5), (3, 2, 1, 0, 4, 5),
])
def test_two_halves_merge_full_young_columns(perm):
    n = len(perm)
    a = n//2
    pending = tuple(int(j not in perm[:a]) for j in range(n))
    u, v = _placement((1,)*n, pending)
    g = tuple(u.index(y) for y in perm[:a])
    h = tuple(v.index(y) for y in perm[a:])
    multiple = False
    for alpha in sr.shapes(n):
        target = sqrt(float(sr.density(alpha))) * sr.action((), alpha, perm)
        result = np.zeros_like(target)
        for xi in sr.shapes(a):
            for omega in sr.shapes(n-a):
                child = sqrt(float(sr.density(xi)*sr.density(omega))) * np.kron(
                    sr.action((), xi, g), sr.action((), omega, h))
                for copy in range(len(sr.subduction(xi, omega, alpha))):
                    multiple |= copy > 0
                    x = _induction(xi, omega, alpha, pending, copy)
                    y = _suffix(xi, omega, alpha, copy)
                    result += x @ child @ y.T
        np.testing.assert_allclose(result, target, atol=1e-12)
    assert multiple == (n >= 6)


@pytest.mark.parametrize("width", [1024, 16384])
def test_large_offset_needs_no_explicit_polar_operation(width):
    from skew_unit import frames

    cells = [(1, width+1), (1, width+2), (2, width+1), (3, 1), (4, 1)]
    n = len(cells)
    skew, induced, polar, _, _, _ = frames(cells)
    for perm in skew:
        np.testing.assert_allclose(skew[perm] @ polar, polar @ induced[perm], atol=1e-12)
        assert np.linalg.norm(skew[perm]-induced[perm], ord=2) < n*n/(width-n)
    assert np.linalg.norm(polar-np.eye(len(polar)), ord=2) < 2*n*n/(width-n)
