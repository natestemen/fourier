"""Exchange consecutive vertical and horizontal runs by a square exterior power.

Rows index a horizontal-first intermediate S and columns a vertical-first
intermediate R.  Both vertical eigenvectors use increasing-content phase.
The dense reference computes the block permutation in the skew Young
representation, independently of the interlacing and exterior formulas.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb, prod, sqrt

import numpy as np

if __package__:
    from .pieri_stream import add_content, add_row, addable_rows, contains, skew_weight, strip
else:
    from pieri_stream import add_content, add_row, addable_rows, contains, skew_weight, strip


def _less(left, right):
    return sum(a < b for a in left for b in right)


@dataclass(frozen=True)
class Ribbons:
    low: tuple
    high: tuple
    up_start: tuple
    up_end: tuple
    rows: dict  # content -> row of the unique cell


def ribbons(base, end):
    """Southwest-to-northeast content intervals and mandatory vertical boxes."""
    if not contains(end, base):
        raise ValueError("base must lie in end")
    rows = {}
    for i, hi in enumerate(end, 1):
        lo = base[i-1] if i <= len(base) else 0
        for j in range(lo+1, hi+1):
            d = j-i
            if d in rows:
                raise ValueError("skew shape contains a two-by-two square")
            rows[d] = i
    low, high, up_start, up_end = [], [], [], []
    for d in sorted(rows):
        if d-1 not in rows:
            low.append(d)
        if d+1 not in rows:
            high.append(d)
        elif rows[d+1] == rows[d]-1:
            up_start.append(d)
            up_end.append(d+1)
        else:
            assert rows[d+1] == rows[d]
    return Ribbons(tuple(low), tuple(high), tuple(up_start), tuple(up_end), rows)


def square_cauchy(x, y):
    """Strict square interlacing, with no constant column."""
    if len(x) != len(y) or any(
        y[i] >= x[i] or (i and x[i-1] >= y[i]) for i in range(len(y))
    ):
        raise ValueError("need y[0] < x[0] < y[1] < x[1] < ...")
    a = [sqrt(prod(q-p for p in y)/prod(q-t for t in x if t != q)) for q in x]
    b = [sqrt(-prod(p-q for q in x)/prod(p-t for t in y if t != p)) for p in y]
    return np.outer(a, b)/(np.array(x)[:, None]-np.array(y)[None, :])


def _adjust(shape, labels, rows, change):
    parts = list(shape) + [0]*max(0, max(rows.values(), default=0)-len(shape))
    for d in labels:
        parts[rows[d]-1] += change
    assert all(a >= b for a, b in zip(parts, parts[1:])) and min(parts, default=0) >= 0
    return tuple(t for t in parts if t)


@dataclass(frozen=True)
class Exchange:
    horizontal: tuple
    vertical: tuple
    one_particle: np.ndarray
    row_phases: tuple
    col_phases: tuple
    matrix: np.ndarray


def exchange(base, end, h):
    """V_h then H_k to H_k then V_h, with fixed outer boundaries."""
    r = ribbons(base, end)
    c = len(r.low)
    v = h-len(r.up_start)
    if not 0 <= v <= c:
        raise ValueError("vertical length does not fit the ribbons")
    b = square_cauchy(tuple(d+1 for d in r.high), r.low)
    subsets = tuple(combinations(range(c), v))
    horizontal, vertical, row_phases, col_phases = [], [], [], []
    constant = comb(h, 2)-comb(v, 2)+_less(r.up_start, r.up_end)
    for chosen in subsets:
        high = tuple(r.high[i] for i in chosen)
        low = tuple(r.low[i] for i in chosen)
        horizontal.append(_adjust(end, r.up_start+high, r.rows, -1))
        vertical.append(_adjust(base, r.up_end+low, r.rows, 1))
        row_phases.append((-1)**(constant+_less(high, r.up_end)))
        col_phases.append((-1)**_less(r.up_start, low))
    matrix = np.array([
        [row_phases[i]*col_phases[j]*np.linalg.det(b[np.ix_(u, w)])
         for j, w in enumerate(subsets)]
        for i, u in enumerate(subsets)
    ])
    return Exchange(tuple(horizontal), tuple(vertical), b, tuple(row_phases),
                    tuple(col_phases), matrix)


@lru_cache(maxsize=2048)
def _paths(base, end):
    """All legal skew words, for the small Young-action comparison only."""
    if base == end:
        return (((), ()),)
    result = []
    for row in addable_rows(base):
        new = add_row(base, row)
        if contains(end, new):
            for word, contents in _paths(new, end):
                result.append(((row,)+word, (add_content(base, row),)+contents))
    return tuple(result)


def _seed(base, end, size, sign):
    # Classify each skew order by its midpoint. The sign-projected spaces
    # on the two sides use opposite characters.
    paths = _paths(base, end)
    seeds = {}
    for i, (word, contents) in enumerate(paths):
        mid = base
        for row in word[:size]:
            mid = add_row(mid, row)
        if strip(base, mid, sign) and strip(mid, end, -sign):
            if mid not in seeds:
                seeds[mid] = np.zeros(len(paths))
            seeds[mid][i] = skew_weight(contents[:size], sign)*skew_weight(contents[size:], -sign)
    return seeds


def direct_exchange(base, end, h):
    """Dense skew Young action of the block exchange; also return leakage."""
    result = exchange(base, end, h)
    k = sum(end)-sum(base)-h
    paths = _paths(base, end)
    pos = {word: i for i, (word, _) in enumerate(paths)}
    before = _seed(base, end, h, -1)
    after = _seed(base, end, k, 1)
    if set(before) != set(result.vertical) or set(after) != set(result.horizontal):
        raise AssertionError("ribbon assignments differ from independent skew seeds")
    v = np.column_stack([before[r] for r in result.vertical])
    u = np.column_stack([after[s] for s in result.horizontal])
    # Move each successive horizontal token across the entire vertical group.
    for a in range(k):
        for i in range(h+a-1, a-1, -1):
            new = np.zeros_like(v)
            for j, (word, d) in enumerate(paths):
                inv = 1/(d[i+1]-d[i])
                new[j] += inv*v[j]
                if abs(inv) < 1:
                    swapped = word[:i]+(word[i+1], word[i])+word[i+2:]
                    new[pos[swapped]] += sqrt(1-inv**2)*v[j]
            v = new
    matrix = u.T @ v
    return matrix, v-u @ matrix
