"""Normalized two-color kernel, paired LR encoding, and physical Hodge Bell lift."""

from collections import defaultdict
from itertools import combinations
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from experiments.collective_reset import _closed, _margins
from experiments.color_kernel import action, dim, kernel, paths
from experiments.fused_paths import _rectangle
from experiments.hahn_circuit import Lattice, hahn_matrix
from experiments.joint_seed import _reversed
from experiments.pieri_stream import difference, skew_weight
from experiments.streaming_induction import add_row, added_row


def _signed(path, length, sign):
    result, weight = [path[0]], 1.
    for i in range(0, len(path)-1, length):
        contents = tuple(difference(path[j], path[j+1])[0] for j in range(i, i+length))
        if len(set(contents)) != len(contents):
            return None, 0.
        weight *= skew_weight(contents, sign)
        result.append(path[i+length])
    return tuple(result), weight


def _fixture(p, w, b, d, e):
    """Two rectangles, with d the length of each of the last p rows."""
    q = p+e
    theta, alpha, peak = (w,)*p, (b,)*q, (w+b-d,)*p + (b,)*e + (d,)*p
    m = b*q
    skew, straight = paths(theta, peak), paths((), alpha)
    row = ((),)+tuple((b,)*i+(j,) for i in range(q) for j in range(1, b+1))
    col = ((),)+tuple((i+1,)*j + ((i,)*(q-j) if i else ())
                      for i in range(b) for j in range(1, q+1))
    # Construct J by starting at row reading and intertwining adjacent moves.
    hor = [_signed(v, b, 1) for v in skew]
    (reference,) = {v for v, x in hor if x}
    embeddings = {row: np.array([x for _, x in hor])}
    todo = [row]
    while todo:
        word = todo.pop()
        for i in range(m-1):
            a, mid, c = word[i:i+3]
            x, y = added_row(a, mid), added_row(mid, c)
            dist = (c[y-1]-y)-(mid[x-1]-x)
            if abs(dist) <= 1:
                continue
            other = word[:i+1]+(add_row(a, y),)+word[i+2:]
            if other in embeddings:
                continue
            perm = list(range(m))
            perm[i], perm[i+1] = perm[i+1], perm[i]
            image = action(theta, peak, tuple(perm)) @ embeddings[word]
            embeddings[other] = (image-embeddings[word]/dist)/sqrt(1-dist**-2)
            todo.append(other)
    j = np.stack([embeddings[k] for k in straight], axis=1)
    np.testing.assert_allclose(j.T @ j, np.eye(len(straight)), atol=1e-12, rtol=0)
    return theta, alpha, peak, skew, straight, j, embeddings[col], reference


def _amplitudes(p, w, b, d, e=0):
    h = min(w, b)
    hahn = hahn_matrix(Lattice(w, w+e, b, b+e, p))
    for x in combinations(range(h+p), p):
        xi = tuple(i-j for i, j in enumerate(x, h) if i > j)
        yield xi, np.linalg.det(hahn[d:d+p, x])


def _hodge_state(b, p, amplitudes):
    """Physical projectors for all shapes, followed by the Hodge map and reorder."""
    m = p*b
    system = defaultdict(float)
    margins = {_margins(mask, b, p) for mask in range(1 << m)}
    for row, col in margins:
        masks, label, basis = _closed(row, col)
        weights = [amplitudes.get(word[p], 0.) for word in label]
        for i, mask in enumerate(masks):
            for j, other in enumerate(masks):
                other_inv = (1 << m)-1-other
                # Hodge on the second Bell copy. Then interleave the two colors by row.
                cross = sum((other_inv & ((1 << pos)-1)).bit_count()
                            for pos in range(m) if other >> pos & 1)
                cross += sum((other_inv & ((1 << (p*(pos//p)))-1)).bit_count()
                             for pos in range(m) if mask >> pos & 1)
                system[other_inv, mask] += ((-1)**cross
                                            * np.dot(basis[:, i]*weights, basis[:, j]))
    return system


@pytest.mark.parametrize('p,w,b,d', [(1, 2, 3, 1), (2, 2, 2, 1), (2, 2, 2, 2),
                                      (2, 1, 2, 1), (3, 1, 2, 1), (2, 2, 3, 1), (2, 1, 3, 1),
                                      (2, 2, 3, 2), (2, 1, 1, 1), (2, 2, 4, 2)])
def test_two_color_hahn_and_physical_tables(p, w, b, d, e=0):
    q = p+e
    theta, alpha, peak, skew, straight, j, vcol, reference = _fixture(p, w, b, d, e)
    m = q*b
    amps = dict(_amplitudes(p, w, b, d, e))
    assert abs(sum(v*v for v in amps.values())-1) < 1e-12
    out, bell = {}, {}
    for xi, coeff in amps.items():
        s = sum(xi)
        nu = tuple(b-i for i in reversed(xi+(0,)*(q-len(xi))) if b > i)
        mult = dim(xi)*dim(nu)
        bell[xi] = coeff/sqrt(comb(m, s)*mult/dim(alpha))
        out[xi] = coeff/sqrt(mult)
    for s in {sum(xi) for xi in amps}:
        scaled = sqrt(factorial(m)*comb(m, s))/dim(alpha)
        actual = scaled * (j.T @ kernel(theta, peak, (m-s, s)) @ j)
        expected = np.diag([out.get(tab[s], 0.) for tab in straight])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    vertical = defaultdict(float)
    for word, amp in zip(skew, vcol, strict=True):
        path, wt = _signed(word, q, -1)
        if wt:
            vertical[path] += wt*amp
    direct = defaultdict(float)
    for v, a in vertical.items():
        if abs(a) < 1e-13:
            continue
        for u, h, outer, c in _rectangle(v, reference):
            child = (_reversed(u, w, p), _reversed(h, w, p))
            for _, _, inner, e in _rectangle(*child):
                direct[outer, int(f'{inner:0{m}b}'[::-1], 2)] += a*c*e
    physical = _hodge_state(b, q, bell)
    assert abs(sum(x*x for x in direct.values())-1) < 1e-12
    assert max(abs(direct[k]-physical[k]) for k in direct.keys() | physical.keys()) < 1e-12


@pytest.mark.parametrize('p,t', [(1, 1), (2, 1), (2, 2), (3, 3), (5, 4), (4, 7)])
def test_endpoint_distribution(p, t):
    amps = dict(_amplitudes(p, t, 2*t, t))
    for xi, value in amps.items():
        cells = [(i, j) for i, width in enumerate(xi) for j in range(width)]
        u = dim(xi)*prod(p+j-i for i, j in cells)//factorial(len(cells))
        ratio = prod((t+i-j)/(2*t+i-j) for i, j in cells)
        assert abs(value - amps[()] * (-1)**len(cells) * u * sqrt(ratio)) < 1e-12
    assert abs(sum(sum(k)*v*v for k, v in amps.items())-p*p*t/(2*p+t)) < 1e-11


@pytest.mark.parametrize('p,w,b,d,e', [(1, 2, 2, 2, 1), (1, 1, 2, 1, 1), (2, 1, 2, 1, 1)])
def test_matched_unequal_heights(p, w, b, d, e):
    test_two_color_hahn_and_physical_tables(p, w, b, d, e)


def _walk_weight(word, p, w):
    result = 1.
    current = tuple(range(p-1, -1, -1))
    for j, shape in enumerate(word[1:]):
        lower = shape[p:] + (0,)*(2*p-len(shape))
        nxt = tuple(min(w,j+1)-lower[p-1-i]+p-1-i for i in range(p))
        d = abs(w-j)
        for old, new in zip(current, nxt, strict=True):
            if j < w:
                d0, n, step = d-1, new, new-old
            else:
                d0, n, step = d, old, old-new
            assert step in (0, 1)
            if step == 0:
                result *= (n+d0+1)/sqrt((2*n+d0+1)*(2*n+d0+2))
            else:
                result *= n/sqrt((2*n+d0)*(2*n+d0+1))
        current = nxt
    return result


@pytest.mark.parametrize('p,w,b,d', [(1, 2, 3, 1), (2, 2, 2, 1), (2, 2, 3, 1),
                                      (2, 2, 4, 2), (2, 1, 3, 1), (3, 1, 2, 1)])
def test_column_line_as_signed_walk(p, w, b, d):
    _, _, _, skew, _, _, vcol, _ = _fixture(p, w, b, d, 0)
    vertical = defaultdict(float)
    for word, amp in zip(skew, vcol, strict=True):
        path, wt = _signed(word, p, -1)
        if wt:
            vertical[path] += wt*amp

    weights = {}
    for path in vertical:
        if all(all(a+b0 == w+j for a, b0 in zip(shape[:p],
                                                 (shape[p:]+(0,)*(2*p-len(shape)))[::-1],
                                                 strict=True))
               for j, shape in enumerate(path)):
            weights[path] = _walk_weight(path, p, w)
    scale = (-1)**(b*comb(p, 2))/sqrt(sum(weights.values()))
    for path, amp in vertical.items():
        assert abs(amp - scale*sqrt(weights.get(path, 0.))) < 1e-12
