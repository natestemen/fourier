"""Small full QFT with live band changes and exterior cells on an open cut.

For a nontrivial switch at tiny sizes take each chunk as a straight band,
ordered by its supplied index. Each pair uses H on the smaller index, V
on the larger. We expand after every run pair for this dense reference.
Only the list of legal boundary labels is borrowed from frontier_seed.
The transitions use the signed exterior formula, never the stored cut
matrix. The complete ordinary group transform is an independent oracle.
"""

from functools import lru_cache
from itertools import permutations, product
from math import factorial, sqrt

import numpy as np

if __package__:
    from .double_pieri import cell
    from .frontier_cell import expand_endpoints
    from .frontier_seed import _events, frontier_actions, frontier_transform
    from .pieri_stream import add_content, add_row, skew_weight, strip, transpose
    from .streaming_induction import added_row, fourier_basis, partitions, tableaux
    from .strip_lift import representation
else:
    from double_pieri import cell
    from frontier_cell import expand_endpoints
    from frontier_seed import _events, frontier_actions, frontier_transform
    from pieri_stream import add_content, add_row, skew_weight, strip, transpose
    from streaming_induction import added_row, fourier_basis, partitions, tableaux
    from strip_lift import representation


_cut = lru_cache(maxsize=128)(frontier_transform)


def _path(shape, word):
    out = [shape]
    for row in word:
        out.append(add_row(out[-1], row))
    return tuple(out)


def _weight(path, sign):
    if not strip(path[0], path[-1], sign):
        return 0.
    return skew_weight(tuple(add_content(a, added_row(a, b))
                             for a, b in zip(path, path[1:])), sign)


@lru_cache(maxsize=128)
def _cross(heights, x, h, y, k, sign):
    """Partial isometry on the promised run characters, zero off that sector."""
    assert heights[y:y+k] == (x,)*k
    new = heights[:y]+(x+h,)*k+heights[y+k:]
    before = _cut(heights).basis
    where = {key: i for i, key in enumerate(_cut(new).basis)}
    out = np.zeros((len(where), len(before)))
    for j, (edges, path) in enumerate(before):
        matches = tuple((d, i) for d, i in edges if y < d <= y+k and x < i <= x+h)
        if len(matches) > 1:
            continue
        outside = tuple(e for e in edges if e not in matches)
        events = _events(heights, edges)
        start = sum(e < -x-h or 0 < e <= y for e in events)
        a = sum(x < -e <= x+h for e in events)
        c = sum(y < e <= y+k for e in events)
        mid, stop = start+a, start+a+c
        r, base, s = path[start], path[mid], path[stop]
        weight = _weight(path[start:mid+1][::-1], sign)*_weight(path[mid:stop+1], -sign)
        if not weight:
            continue
        if matches:
            d, i = matches[0]
            later_rows = sum(i < -e <= x+h for e in events)
            later_cols = sum(d < e <= y+k for e in events)
            weight *= sign**later_rows*(-sign)**later_cols/sqrt((a+1)*(c+1))
        entries = cell(base, r, s, len(matches), sign, -sign)
        for (left, right), z in expand_endpoints(r, s, sign, entries).items():
            rise, fall = _path(r, right), _path(s, left)[::-1]
            assert rise[-1] == fall[0]
            route = path[:start]+rise+fall[1:]+path[stop+1:]
            out[where[outside, route], j] += weight*z
    return new, out


@lru_cache(maxsize=128)
def _units(heights, start, right, shape):
    size = sum(shape)
    _, target = frontier_actions(_cut(heights), start, size, right)
    reps = np.array([representation(shape, p) for p in permutations(range(1, size+1))])
    return np.einsum('gij,gab->ijab', reps*len(tableaux(shape))/factorial(size), target)


def _seed(shape, sign):
    if sign == 1:
        word = tuple(i for i, x in enumerate(shape, 1) for _ in range(x))
    else:
        word = tuple(i for x in transpose(shape) for i in range(1, x+1))
    return tableaux(shape).index(word)


def _branches(blocks, right):
    choices = []
    for i, size in enumerate(blocks):
        choices.append([(sum(blocks[:i]), right, tuple(part), j)
                        for part in partitions(size) for j in range(len(tableaux(tuple(part))))])
    return tuple(product(*choices))


def _fourier_rows(n):
    rows = {}
    for i, (edges, path) in enumerate(_cut((n,)*n).basis):
        assert not edges
        q, p = path[:n+1], path[n:][::-1]
        words = [tuple(added_row(a, b) for a, b in zip(t, t[1:])) for t in (p, q)]
        rows[path[n], *words] = i
    return [rows[key] for key in fourier_basis(n)]


def band_transform(left, right, *, omit_switch=False):
    """Reconstruct all columns, summing the saved-label branches coherently."""
    n = sum(left)
    if sum(right) != n or min(left+right) < 1:
        raise ValueError("positive band sizes with equal total required")
    result = np.zeros((factorial(n),)*2)
    leak = 0.
    for image, domain in product(_branches(left, False), _branches(right, True)):
        heights = (0,)*n
        index = {key: j for j, key in enumerate(_cut(heights).basis)}
        state = np.eye(factorial(n))[[index[tuple(enumerate(p, 1)), ((),)]
                                     for p in permutations(range(1, n+1))]].T
        active = {}
        for start, side, shape, saved in image+domain:
            row = _seed(shape, 1)
            state = _units(heights, start, side, shape)[row, saved] @ state
            active[start, side] = row
        initial = np.linalg.norm(state)
        for j, col in enumerate(domain):
            for i, row in enumerate(image):
                sign = 1 if i <= j else -1
                for (start, side, shape, _), target in ((row, sign), (col, -sign)):
                    new = _seed(shape, target)
                    old = active[start, side]
                    if new != old:
                        if not (omit_switch and any(heights)):
                            state = _units(heights, start, side, shape)[new, old] @ state
                        active[start, side] = new
                _, _, a, _ = row
                _, _, b, _ = col
                y = col[0]
                for k in (transpose(b) if sign == 1 else b):
                    x = row[0]
                    for h in (a if sign == 1 else transpose(a)):
                        heights, op = _cross(heights, x, h, y, k, sign)
                        state = op @ state
                        x += h
                    y += k
                leak = max(leak, abs(initial-np.linalg.norm(state)))
        assert heights == (n,)*n
        for start, side, shape, saved in image+domain:
            state = _units(heights, start, side, shape)[saved, active[start, side]] @ state
        result += state
    return result[_fourier_rows(n)], leak
