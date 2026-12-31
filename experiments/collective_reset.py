"""Small matrix checks for the collective reset and closed-grid reduction."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .fused_frontier import _initial
from .open_window import evolve
from .pieri_stream import transpose


def _casimir(weight):
    d = len(weight)
    return sum(v * (v + d - 1 - 2*i) for i, v in enumerate(weight))


def _raising_gram(words, i, j):
    # E_ij changes one occurrence of j into i in an ordinary tensor power.
    indices = {word: t for t, word in enumerate(words)}
    op = np.zeros((len(words), len(words)))
    for column, word in enumerate(words):
        for k, letter in enumerate(word):
            if letter == j:
                op[indices[word[:k] + (i,) + word[k+1:]], column] += 1
    return op.T @ op


def reset_gains(k, degree):
    """Two complementary blocks, comparing the actual weight gain with the root sum.

    At fixed weight and degree <= 3 the local Casimir distinguishes the
    local irreps. This avoids selecting any basis for their multiplicities.
    """
    assert k in (4, 6) and 1 <= degree <= 3
    words = list(product(range(k), repeat=degree))
    groups = defaultdict(list)
    for t, word in enumerate(words):
        groups[tuple(word.count(i) for i in range(k))].append(t)
    roots = {pair: 2*_raising_gram(words, *pair) for pair in combinations(range(k), 2)}
    total = sum(roots.values())
    r = k // 2
    partitions = {}
    for shape in product(range(degree+1), repeat=r):
        if sum(shape) <= degree and tuple(sorted(shape, reverse=True)) == shape:
            key = sum(shape), _casimir(shape)
            assert key not in partitions
            partitions[key] = shape

    def gain(block):
        local = sum(roots[pair] for pair in combinations(block, 2))
        change = np.zeros_like(local)
        for weight, ix in groups.items():
            part = tuple(weight[i] for i in block)
            eigen, vectors = np.linalg.eigh(local[np.ix_(ix, ix)])
            gains = []
            for e in eigen:
                assert abs(e - round(e)) < 1e-10
                highest = partitions[sum(part), round(e) + _casimir(part)]
                new = list(weight)
                for i, n in zip(block, highest, strict=True):
                    new[i] = n
                gains.append(_casimir(new) - _casimir(weight))
            change[np.ix_(ix, ix)] = (vectors * gains) @ vectors.T
        return change, local

    layers = []
    for rest in combinations(range(1, k), r-1):
        a = (0,) + rest
        b = tuple(i for i in range(k) if i not in a)
        actual_a, bound_a = gain(a)
        actual_b, bound_b = gain(b)
        layers.append((actual_a + actual_b, bound_a + bound_b))
    return total, layers


def _margins(mask, p, q):
    rows = [(mask >> (i * q)) & ((1 << q) - 1) for i in range(p)]
    return (tuple(row.bit_count() for row in rows),
            tuple(sum((row >> j) & 1 for row in rows) for j in range(q)))


def _lengths(chain):
    return tuple(sum(b) - sum(a) for a, b in zip(chain, chain[1:]))


@lru_cache(maxsize=64)
def _closed(v, h):
    # All binary tables with the requested margins, with no old chains.
    p, q = len(v), len(h)
    options = [[sum(1 << j for j in s) for s in combinations(range(q), count)]
               for count in v]
    masks = [sum(row << (i * q) for i, row in enumerate(rows))
             for rows in product(*options)]
    masks = [m for m in masks if _margins(m, p, q)[1] == h]
    start = [(((),) * (p + q + 1), m) for m in masks]
    end, matrix = evolve(start, v, q, 2)
    return masks, [path for path, _ in end], matrix


def _inverse(v_path, h_path):
    assert v_path[-1] == h_path[-1]
    masks, paths, matrix = _closed(_lengths(v_path), _lengths(h_path))
    row = paths.index(h_path + v_path[-2::-1])
    return zip(masks, matrix[row], strict=True)


def _columns(shape, p):
    return tuple(tuple(min(x, i) for x in shape) if i else () for i in range(p + 1))


def _join(left, right, p, x, y):
    return sum((((left >> (i*x)) & ((1 << x)-1))
                | (((right >> (i*y)) & ((1 << y)-1)) << x)) << (i*(x+y))
               for i in range(p))


def four_closed(r, s, v, h):
    """Compare the entire padded image, including components off the desired cut."""
    p, q = len(v), len(h)
    a, x = max(1, s[0] if s else 0), max(1, len(r))
    hr = tuple(r[:j] for j in range(x + 1))
    vs = _columns(s, a)
    start = sorted(_initial(v, h, r, s, True))
    assert start
    end, direct = evolve(start, v, q, 0)
    masks, paths, full = _closed(_lengths(vs) + v, _lengths(hr) + h)
    raw = np.zeros((len(masks), len(start)))
    for col, (path, se) in enumerate(start):
        corner = _columns(path[p], a)
        middle = defaultdict(float)
        for left, amp in _inverse(corner + path[p-1::-1], hr):
            nw, sw = left & ((1 << (a*x))-1), left >> (a*x)
            ms, cuts, nw_grid = _closed(*_margins(nw, a, x))
            for cut, beta in zip(cuts, nw_grid[:, ms.index(nw)], strict=True):
                middle[sw, cut] += amp * beta
        for (sw, cut), amp in middle.items():
            if cut[x:][::-1] != corner:
                assert abs(amp) < 1e-13
                continue
            for top, gamma in _inverse(vs, cut[:x+1] + path[p+1:]):
                table = top | (_join(sw, se, p, x, q) << (a*(x+q)))
                raw[masks.index(table), col] += amp * gamma
    target = np.zeros_like(raw)
    for row, (path, mask) in enumerate(end):
        assert not mask
        target[paths.index(hr[:-1] + path + vs[-2::-1])] = direct[row]
    return full @ raw, target


@lru_cache(maxsize=16)
def _closed_degree(p, q, degree):
    """Raw table to signed chain pair, across all margins in one degree."""
    masks = [sum(1 << i for i in sites) for sites in combinations(range(p*q), degree)]
    lookup = {m: i for i, m in enumerate(masks)}
    matrix = np.zeros((len(masks), len(masks)))
    labels = []
    for v, h in sorted({_margins(m, p, q) for m in masks}):
        group, paths, block = _closed(v, h)
        matrix[len(labels):len(labels)+len(paths), [lookup[m] for m in group]] = block
        labels.extend((path[q:][::-1], path[:q+1]) for path in paths)
    return lookup, labels, matrix


def prefix_action(p, q, degree, axis, i, j):
    """E_ij in the signed grid basis from row-major fermion operators."""
    lookup, labels, grid = _closed_degree(p, q, degree)
    raising = np.zeros_like(grid)
    for mask, col in lookup.items():
        for t in range((p, q)[1-axis]):
            a, b = (i*q+t, j*q+t) if axis == 0 else (t*q+i, t*q+j)
            if mask & (1 << b) and not mask & (1 << a):
                between = (1 << b) - (1 << (a+1))
                row = lookup[mask ^ (1 << a) ^ (1 << b)]
                raising[row, col] = (-1)**(mask & between).bit_count()
    return labels, grid @ raising @ grid.T


def _inversions(seq):
    return sum(a > b for a, b in combinations(seq, 2))


def _twist(chain, vertical):
    cells, exponent = [], 0
    for before, after in zip(chain, chain[1:]):
        run = [(i, j) for i, width in enumerate(after)
               for j in range(before[i] if i < len(before) else 0, width)]
        cells.extend(run)
        exponent += _inversions([j-i if vertical else i-j for i, j in run])
    return (-1)**(_inversions(cells) + exponent)


def signed_transpose(p, q, degree):
    """Test both chain phases and the parity of the occupied table transpose."""
    masks, labels, forward = _closed_degree(p, q, degree)
    other_masks, other_labels, reverse = _closed_degree(q, p, degree)
    rows, row_signs, cols, col_signs = [], [], [], []
    for v, h in labels:
        rows.append(other_labels.index((tuple(map(transpose, h)), tuple(map(transpose, v)))))
        row_signs.append(_twist(v, True) * _twist(h, False))
    for m in masks:
        sites = [j*p+i for i in range(p) for j in range(q) if m & (1 << (i*q+j))]
        cols.append(other_masks[sum(1 << t for t in sites)])
        col_signs.append((-1)**_inversions(sites))
    return forward, reverse[np.ix_(rows, cols)] * np.outer(row_signs, col_signs)
