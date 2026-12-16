"""A product of two binary trees of crossed recouplings, tested against S_n.

Each live node stores a shape with two independent LR indices. An index
is consumed when passing the node horizontally or vertically. After the
last pass only the coupled row and column representation bases survive.
This enumerates coherent paths for comparison. It is not a circuit cost.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import sqrt
import numpy as np

if __package__:
    from .square_recoupling import Input, action, density, kernel, subduction, _cat, dim
else:
    from square_recoupling import Input, action, density, kernel, subduction, _cat, dim


def tree(n, start=0, *, comb=False):
    """Internal nodes follow both children. Keys are half-open intervals."""
    if n < 1:
        raise ValueError("need a nonempty tree")
    root = (start, start+n)
    if n == 1:
        return {root: ()}
    size = n-1 if comb else n//2
    a, b = tree(size, start, comb=comb), tree(n-size, start+size, comb=comb)
    return {**a, **b, root: (next(reversed(a)), next(reversed(b)))}


def _column_key(data):
    return tuple(sorted(data.items()))


@lru_cache(maxsize=2048)
def _move(r, s, alpha, beta, inp):
    ins, outs, mat = kernel(r, s, alpha, beta)
    return tuple(zip(outs, mat[:, ins.index(inp)], strict=True))


def _initial(g, rows, cols):
    d = {}
    for i, j in product(rows, cols):
        if not rows[i] or not cols[j]:
            count = sum(i[0] <= g[c] < i[1] for c in range(*j))
            d[i, j] = ((1,)*count, 0 if rows[i] else None, 0 if cols[j] else None)
    return d


def _step(d, i, j, rows, cols):
    a, b = rows[i]
    c, e = cols[j]
    # Both LR indices of each corner have already been used if present.
    corners = [d.pop(key) for key in ((a,c), (b,c), (a,e), (b,e))]
    assert all(x is None and y is None for _, x, y in corners)
    r, u, ry = d[i,c]
    s, sx, v = d[a,j]
    alpha, ax, p = d[b,j]
    beta, q, by = d[i,e]
    d[i,c], d[a,j] = (r, None, ry), (s, sx, None)
    d[b,j], d[i,e] = (alpha, ax, None), (beta, None, by)
    inp = Input(*(t for t, _, _ in corners), u, v, p, q)
    for out, weight in _move(r, s, alpha, beta, inp):
        if abs(weight) > 1e-13:
            d[i, j] = tuple(out)
            yield _column_key(d), weight


def tree_column(g, rows, cols, *, schedule="levels"):
    """Destination convention. All endpoints and multiplicity labels are live."""
    nodes = [(i,j) for i in rows if rows[i] for j in cols if cols[j]]
    if schedule == "levels":
        # Heights keep children strictly ahead of parents for unbalanced trees too.
        height = {}
        for tr in (rows, cols):
            for u, children in tr.items():
                height[id(tr), u] = 1+max((height[id(tr),v] for v in children), default=-1)
        nodes.sort(key=lambda e: height[id(rows),e[0]] + height[id(cols),e[1]])
    elif schedule == "cols":
        nodes = [(i,j) for j in cols if cols[j] for i in rows if rows[i]]
    elif schedule != "rows":
        raise ValueError("bad ordering")
    live = {_column_key(_initial(g, rows, cols)): 1.}
    for i, j in nodes:
        after = defaultdict(float)
        for key, amp in live.items():
            for out, weight in _step(dict(key), i, j, rows, cols):
                after[out] += amp*weight
        live = after
    return live


def _index(data, tr, root, side):
    def descend(node):
        key = (node, root) if side == 0 else (root, node)
        lam = data[key][0]
        if not tr[node]:
            return lam, np.ones(1)
        a, b = map(descend, tr[node])
        c = data[key][side+1]
        v = np.zeros(dim(lam))
        v[_cat((), a[0], lam)] = np.kron(a[1], subduction(a[0], b[0], lam)[c] @ b[1])
        return lam, v
    return descend(root)


def check_column(g, rows, cols, schedule="levels"):
    """Convert output tree vectors to orthogonal Young matrices for comparison."""
    v = tree_column(g, rows, cols, schedule=schedule)
    root = (0,len(g))
    matrices = {}
    for key, amp in v.items():
        data = dict(key)
        assert len(data) == len(rows)+len(cols)-1
        t, row = _index(data, rows, root, 0)
        same, col = _index(data, cols, root, 1)
        assert t == same
        matrices[t] = matrices.get(t, 0) + amp*np.outer(row, col)
    assert abs(sum(float(np.sum(x*x)) for x in matrices.values())-1) < 1e-11
    return max(np.max(abs(m-sqrt(density(t))*action((),t,g))) for t,m in matrices.items())


def check(n):
    rows, cols = tree(n), tree(n)
    return max(check_column(g, rows, cols) for g in permutations(range(n)))


if __name__ == "__main__":
    for size in range(1, 6):
        print(size, check(size))
