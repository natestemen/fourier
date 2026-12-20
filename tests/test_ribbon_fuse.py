"""Independent skew Young checks of rectangle reversal and vertical holes."""

import math
from pathlib import Path
import sys
from itertools import product

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from panel_swap import _chain_basis, _units  # noqa: E402
from strip_exchange import _paths  # noqa: E402


def _strip_zero(x):
    return tuple(i for i in x if i)


def _pad(x, n):
    return x + (0,)*(n-len(x))


def _reduced(labels):
    # Target order of original tokens, using swaps in execution order.
    ids = list(range(len(labels)))
    for i, j in enumerate(labels):
        for k in range(ids.index(j)-1, i-1, -1):
            yield k
            ids[k], ids[k+1] = ids[k+1], ids[k]


def _young(base, end, order, matrix):
    """Apply ordinary seminormal generators on the skew interval only."""
    paths = _paths(base, end)
    ranks = {row: i for i, (row, _) in enumerate(paths)}
    for i in _reduced(order):
        output = np.zeros_like(matrix)
        for j, (row, content) in enumerate(paths):
            d = content[i+1] - content[i]
            output[j] += matrix[j]/d
            if abs(d) > 1:
                flipped = row[:i] + (row[i+1], row[i]) + row[i+2:]
                output[ranks[flipped]] += math.sqrt(1-d**-2)*matrix[j]
        matrix = output
    return matrix


def _shift(base, end, n, t, matrix, count, inverse=False):
    # Move a prefix of size count through length-t pieces, or undo that action.
    steps = list(range(0, n-count, t))
    for i in reversed(steps) if inverse else steps:
        chunk = min(t, n-count-i)
        labels = list(range(n))
        a, b = (chunk, count) if inverse else (count, chunk)
        labels[i:i+a+b] = labels[i+a:i+a+b]+labels[i:i+a]
        matrix = _young(base, end, labels, matrix)
    return matrix


def _rotate(height, width, matrix):
    end = (width,)*height
    paths = _paths((), end)
    perm = {row: i for i, (row, _) in enumerate(paths)}
    indices = [perm[tuple(height+1-k for k in reversed(row))] for row, _ in paths]
    return (-1)**(width*math.comb(height, 2))*matrix[indices]


@pytest.mark.parametrize("height,width", [(2, 3), (3, 3), (4, 2), (2, 5), (1, 6), (5, 1)])
def test_whole_and_padded_rectangular_reversal(height, width):
    end = (width,)*height
    n = width*height
    order = list(range(n))
    identity = np.eye(len(_paths((), end)))
    rot = _rotate(height, width, identity)
    np.testing.assert_allclose(rot, _young((), end, order[::-1], identity), atol=2e-13)
    for left in range(n):
        for right in range(n-left):
            t = left+right
            expected = order[:left]+order[left:n-right][::-1]+order[n-right:]
            u = identity
            if t:
                u = _shift((), end, n, t, u, left)
            u = _rotate(height, width, u)
            if t:
                u = _young((), end, order[:t][::-1]+order[t:], u)
                u = _shift((), end, n, t, u, t)
                u = _shift((), end, n, t, u, left, inverse=True)
            np.testing.assert_allclose(u, _young((), end, expected, identity), atol=2e-13)


@pytest.mark.parametrize("height,left,right", [(2, 2, 3), (3, 1, 2), (2, 3, 1)])
def test_two_input_subrectangles(height, left, right):
    # Two independent arbitrary tableaux filling a rectangle side by side.
    end = (left+right,)*height
    rank = {row: i for i, (row, _) in enumerate(_paths((), end))}
    basis = np.eye(len(rank))
    first = _paths((), (left,)*height)
    last = _paths((), (right,)*height)
    columns = [rank[x+y] for (x, _), (y, _) in product(first, last)]
    source = basis[:, columns]
    rev1 = _rotate(height, left, np.eye(len(first)))
    rev2 = _rotate(height, right, np.eye(len(last)))
    actual = _rotate(height, left+right, source @ np.kron(rev1, rev2))
    k = height*left
    order = list(range(height*(left+right)))
    expected = _young((), end, order[k:]+order[:k], source)
    np.testing.assert_allclose(actual, expected, atol=2e-13)


def _parity(chain, base):
    cells = []
    for prev, new in zip((base,)+chain, chain):
        prev = _pad(prev, len(new))
        run = sorted((n-i, i) for i, n in enumerate(new) if prev[i] < n)
        cells.extend(run)
    return sum(x > y for i, x in enumerate(cells) for y in cells[i+1:]) % 2


def _dual(base, end, lengths, complement):
    runs = tuple((h, -1) for h in lengths)
    chains, _ = _chain_basis(base, end, runs)
    p = len(lengths)
    start = _pad(base, len(end))
    active = [i for i, n in enumerate(end) if 0 < n-start[i] < p]
    full = sum(n-start[i] == p for i, n in enumerate(end))
    d = len(active)
    short = [h-full for h in lengths]

    def compress(k, shape):
        row = _pad(shape, len(end))
        old = [row[i]-i+j for j, i in enumerate(active)]
        if complement:
            return _strip_zero([start[active[0]]+k-active[0]-x for x in reversed(old)])
        c = start[active[-1]]-active[-1]+d-1 if d else 0
        return _strip_zero([x-c for x in old])

    new_sizes = [d-h for h in short] if complement else short
    new_runs = tuple((h, -1) for h in new_sizes)
    a, b = compress(0, base), compress(p, end)
    images = []
    for chain in chains:
        image = tuple(compress(k, x) for k, x in enumerate(chain, 1))
        images.append((image, (-1)**(_parity(chain, base)+_parity(image, a))))
    return a, b, new_runs, images


def _exchange(base, end, lengths, cut):
    runs = tuple((h, -1) for h in lengths)
    x, before = _chain_basis(base, end, runs)
    y, after = _chain_basis(base, end, runs[cut:]+runs[:cut])
    n = sum(lengths)
    order = list(range(n))
    k = sum(lengths[:cut])
    action = _young(base, end, order[k:]+order[:k], before)
    u = after.T @ action
    np.testing.assert_allclose(action, after @ u, atol=2e-13)
    return x, y, u


@pytest.mark.parametrize("base,end,lengths,cut", [
    ((), (3, 2, 1), (2, 2, 2), 1),
    ((2, 1), (5, 3, 1), (2, 2, 2), 2),
    ((2, 1), (5, 3, 1), (1, 2, 3), 1),
    ((4, 3, 1), (5, 3, 3, 2), (2, 1, 2), 1),
    ((3, 3, 1), (6, 3, 3, 1), (2, 3, 1), 1),
    ((3, 1), (6, 4), (2, 2, 2), 2),
    ((1,), (3, 2, 1), (1, 1, 2, 1), 2),
    ((2, 1), (4, 3, 2), (0, 2, 3, 1), 3),
    ((1, 1), (4, 3, 2), (2, 3, 2), 2),
])
@pytest.mark.parametrize("complement", [False, True])
def test_delete_fixed_rows_and_dualize_whole_panel(base, end, lengths, cut, complement):
    x, y, u = _exchange(base, end, lengths, cut)
    assert len(x)
    actual = _shortened(base, end, lengths, cut, complement)
    np.testing.assert_allclose(u, actual, atol=3e-13)


def _shortened(base, end, lengths, cut, complement):
    a, b, runs, source = _dual(base, end, lengths, complement)
    _, _, _, dest = _dual(base, end, lengths[cut:]+lengths[:cut], complement)
    new = [h for h, _ in runs]
    xp, yp, w = _exchange(a, b, new, cut)
    assert set(xp) == {word for word, _ in source} and len(xp) == len(source)
    assert set(yp) == {word for word, _ in dest} and len(yp) == len(dest)
    total = 0
    for i, j in product(range(cut), range(cut, len(lengths))):
        delta = lengths[i]+lengths[j]-new[i]-new[j]
        assert delta % 2 == 0
        total += lengths[i]*lengths[j]-new[i]*new[j]+delta//2
    raw = w[np.ix_([yp.index(t) for t, _ in dest], [xp.index(s) for s, _ in source])]
    phase = (-1)**total*np.outer([pt for _, pt in dest], [ps for _, ps in source])
    np.testing.assert_allclose(phase*raw, raw, atol=2e-13)
    return raw


@pytest.mark.parametrize("base,end", [((), (3, 2, 2)), ((1,), (4, 3, 1))])
def test_vertical_list_across_unrestricted_chunk(base, end):
    left = ((2, -1), (2, -1))
    _, source = _chain_basis(base, end, left+((1, -1),)*3)
    actual = np.zeros_like(source)
    # Extract each carrier of the last three letters and install its column seed.
    for runs, save, restore in _units(base, end, 3, 4, 0, True, 0):
        assert all(sign == -1 for _, sign in runs)
        _, before = _chain_basis(base, end, left+runs)
        if not before.size:
            np.testing.assert_allclose(save @ source, 0, atol=2e-13)
            continue
        _, after = _chain_basis(base, end, runs+left)
        lengths = tuple(h for h, _ in left+runs)
        move = _shortened(base, end, lengths, len(left), True)
        encoded = before.T @ save @ source
        np.testing.assert_allclose(before @ encoded, save @ source, atol=2e-13)
        actual += restore @ after @ move @ encoded
    expected = _young(base, end, [4, 5, 6, 0, 1, 2, 3], source)
    np.testing.assert_allclose(actual, expected, atol=3e-13)


@pytest.mark.parametrize("base,end,lengths,cut", [
    ((3, 2, 1), (6, 5, 2, 1), (3, 1, 3, 1), 2),
    ((6, 4, 2), (7, 7, 3, 3), (1, 3, 3, 1), 1),
    ((), (4, 3, 1, 1), (3, 2, 1, 3), 2),
])
def test_gale_ryser_blocks(base, end, lengths, cut):
    x, y, expected = _exchange(base, end, lengths, cut)
    assert x
    start = _pad(base, len(end))
    rows = sorted(range(len(end)), key=lambda i: start[i]-end[i])
    cuts = [a for a in range(len(rows)+1) if sum(end[i]-start[i] for i in rows[:a])
            == sum(min(a, h) for h in lengths)]
    assert len(cuts) >= 3
    left = sum(lengths[:cut])
    scalar = left*(sum(lengths)-left)
    signs_x = np.array([(-1)**_parity(chain, base) for chain in x])
    signs_y = np.array([(-1)**_parity(chain, base) for chain in y])
    result = np.ones_like(expected)
    dimension = 1
    for lo, hi in zip(cuts, cuts[1:]):
        keep = sorted(rows[lo:hi])

        def project(shape):
            shape = _pad(shape, len(end))
            c = start[keep[-1]]-keep[-1]+len(keep)-1
            return _strip_zero([shape[i]-i+j-c for j, i in enumerate(keep)])

        sizes = tuple(min(h, hi)-min(h, lo) for h in lengths)
        subbase = project(base)
        xp, yp, part = _exchange(subbase, project(end), sizes, cut)
        dimension *= len(xp)
        scalar -= sum(sizes[:cut])*sum(sizes[cut:])
        src = [tuple(map(project, chain)) for chain in x]
        dst = [tuple(map(project, chain)) for chain in y]
        signs_x *= [(-1)**_parity(chain, subbase) for chain in src]
        signs_y *= [(-1)**_parity(chain, subbase) for chain in dst]
        result *= part[np.ix_([yp.index(t) for t in dst], [xp.index(t) for t in src])]
    assert dimension == len(x)
    actual = (-1)**scalar*result*np.outer(signs_y, signs_x)
    np.testing.assert_allclose(result, actual, atol=3e-13)
    np.testing.assert_allclose(actual, expected, atol=3e-13)


def _mixed_exchange(base, end, v, h):
    left, right = tuple((d, -1) for d in v), tuple((d, 1) for d in h)
    x, before = _chain_basis(base, end, left+right)
    y, after = _chain_basis(base, end, right+left)
    order = list(range(sum(v)+sum(h)))
    k = sum(v)
    return x, y, after.T @ _young(base, end, order[k:]+order[:k], before)


@pytest.mark.parametrize("base,end,v,h,rows", [
    ((), (4, 3, 1), (3, 1), (2, 2), (0, 1)),
    ((), (3, 3, 1, 1), (3, 3), (1, 1), (0, 1)),
    ((2, 2), (6, 3, 3), (1, 3), (2, 2), (0, 2)),
])
def test_mixed_saturated_row_cut(base, end, v, h, rows):
    x, y, expected = _mixed_exchange(base, end, v, h)
    assert len(x)
    a, r = len(rows), len(end)
    start = _pad(base, r)
    assert sum(end[i]-start[i] for i in rows) == sum(min(a, k) for k in v)+sum(h)
    c = start[rows[-1]]-rows[-1]+a-1

    def project(shape, full):
        data = _pad(shape, r)
        return _strip_zero([data[i]-i+j-c-full for j, i in enumerate(rows)])

    def split(chain, runs):
        active, fixed = [], []
        full = 0
        for shape, k in zip(chain, runs):
            if k >= a:
                full += 1
                fixed.append(tuple(_pad(shape, r)[i] for i in range(r) if i not in rows))
            else:
                active.append(project(shape, full))
        return tuple(active), tuple(fixed)

    old = [split(chain, v+(0,)*len(h)) for chain in x]
    new = [split(chain, (0,)*len(h)+v) for chain in y]
    small = tuple(k for k in v if k < a)
    xp, yp, u = _mixed_exchange(project(base, 0), project(end, len(v)-len(small)), small, h)
    actual = np.array([[u[yp.index(t), xp.index(s)] if i == j else 0
                        for s, i in old] for t, j in new])
    np.testing.assert_allclose(actual, expected, atol=3e-13)
