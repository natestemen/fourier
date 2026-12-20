"""Independent Young matrices for two sparse-hole exchange algorithms."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import induction_swaps as swaps  # noqa: E402
from panel_swap import _chain_basis, _units, direct_panel, run_exchange  # noqa: E402
from streaming_induction import added_row, tableau_contents  # noqa: E402
from strip_exchange import _paths  # noqa: E402


def _padded(shape, height):
    return shape+(0,)*(height-len(shape))


def _turn_first(base, end, a, right):
    """Extract only A' and give it a horizontal seed, then restore."""
    out = np.zeros((len(_paths(base, end)),)*2)
    if not a:
        return np.eye(len(out))
    for runs, save, restore in _units(base, end, a, 0, sum(h for h, _ in right), False, 0):
        assert all(s == 1 for _, s in runs)
        op, leak = run_exchange(base, end, runs, right)
        assert not leak
        out += restore @ op @ save
    return out


def _dual_mixed(base, end, height, left, right):
    """Complement two V seeds, turn A' only, undo complement, including empty runs."""
    width = max(base, default=0)

    def dual(shape, k):
        return tuple(width+k-x for x in _padded(shape, height)[::-1] if x != width+k)

    lo, hi = dual(base, 0), dual(end, len(left)+len(right))

    def encoding(runs):
        chains, q = _chain_basis(base, end, runs)
        dual_runs = tuple((height-h, -1) for h, _ in runs)
        flipped, v = _chain_basis(lo, hi, dual_runs)
        images = [tuple(dual(shape, k) for k, shape in enumerate(c, 1)) for c in chains]
        assert set(images) == set(flipped)
        return v[:, [flipped.index(y) for y in images]] @ q.T

    size = sum(height-h for h, _ in left)
    action = _turn_first(lo, hi, size, tuple((height-h, -1) for h, _ in right))
    return encoding(right+left).T @ action @ encoding(left+right)


@pytest.mark.parametrize("height,base,end,widths,b", [
    (3, (), (3, 2, 1), (2, 2), 2),
    (3, (1,), (3, 3, 1), (2, 1), 3),
    (3, (1,), (3, 2, 2), (3, 1), 2),
    (3, (), (2, 2, 1), (3,), 2),
    (2, (), (4, 2), (1, 1, 1), 3),
])
@pytest.mark.parametrize("dual", (False, True))
def test_switching_mixed_coordinates(height, base, end, widths, b, dual):
    left = tuple((h, -1) for h in widths)
    _, q = _chain_basis(base, end, left+((1, -1),)*b)
    assert q.shape[1]
    a = sum(widths)
    total = np.zeros_like(q)
    for runs, save, restore in _units(base, end, b, a, 0, dual, 0):
        if np.linalg.norm(save @ q) < 1e-12:
            continue
        if dual:
            assert all(sign < 0 and h <= height for h, sign in runs)
            action = _dual_mixed(base, end, height, left, runs)
        else:
            action, leak = run_exchange(base, end, left, runs)
            assert not leak
        total += restore @ action @ save @ q
    np.testing.assert_allclose(total, direct_panel(base, end, a, b) @ q, atol=1e-13)


def _omitted(a, b, height):
    r, = [i for i, (x, y) in enumerate(zip(_padded(a, height), _padded(b, height)), 1)
          if x == y]
    return r


@pytest.mark.parametrize("height,base,end,n", [
    (2, (), (3, 2), 4),
    (2, (2, 1), (4, 3), 3),
    (3, (2, 1), (5, 3, 2), 3),
    (3, (1,), (3, 2, 1), 2),
    (3, (2, 1), (4, 3, 1), 2),
    (4, (1,), (3, 2, 2, 1), 2),
])
def test_square_time_cuts_including_phase(height, base, end, n, monkeypatch):
    dense = ((height-1, -1),)*n
    singleton = ((1, -1),)
    sources, q = _chain_basis(base, end, dense+singleton)
    targets, v = _chain_basis(base, end, singleton+dense)
    assert sources and targets
    expected = v.T @ direct_panel(base, end, n*(height-1), 1) @ q
    # Strip the uniform offset after each dense letter. Translate up by n+1.
    r = tuple(x+n+1 for x in _padded(base, height))
    s = tuple(x+1 for x in _padded(end, height))
    assert all(a >= b for a, b in zip(r, s))
    prefix = tableau_contents(tuple(i for i, h in enumerate(s, 1) for _ in range(h)))
    offset = len(prefix)
    original = swaps.block

    def square(word):
        xs, ys, matrix = original(word)
        assert xs[-1] == -height
        x, y = xs[:-1], ys[1:]
        scale = np.sqrt(np.divide.outer(np.array(x)+height, np.array(y)+height))
        return x, y, matrix[:-1, 1:]*scale

    monkeypatch.setattr(swaps, "block", square)
    rays = tuple(swaps.Ray(offset+t, prefix+w, x) for _, w in _paths(s, r)
                 for t in range(n) for x in square(prefix+w[:t])[0])
    state = np.zeros((len(rays), len(sources)))
    for col, chain in enumerate(sources):
        path = (base,)+chain
        holes = [_omitted(a, b, height) for a, b in zip(path[:n], path[1:])]
        words = tuple(_padded(b, height)[i-1]+n+1-j-i
                      for j, (b, i) in enumerate(zip(path[:n], holes)))[::-1]
        i = added_row(path[-2], path[-1])
        y = s[i-1]-i
        t = words.index(y)
        w = words[:t]+words[t+1:]
        xs, ys, matrix = square(prefix+w[:t])
        for j, x in enumerate(xs):
            state[rays.index(swaps.Ray(offset+t, prefix+w, x)), col] = (
                (-1)**sum(holes)*matrix[j, ys.index(y)])
    for cut in swaps.cuts(offset, offset+n):
        state = swaps.apply_cut(state, swaps.swaps_at_cut(rays, *cut))
    out = np.zeros_like(expected)
    for j, (t, w, x) in enumerate(rays):
        if x in w[t:]:
            np.testing.assert_allclose(state[j], 0, atol=1e-13)
            continue
        word = w[:t]+(x,)+w[t:]
        rows = swaps.decode(word)[1][offset:][::-1]
        index, = [i for i, path in enumerate(targets)
                  if tuple(_omitted(a, b, height) for a, b in zip(path, path[1:])) == rows]
        out[index] = (-1)**sum(rows)*state[j]
    np.testing.assert_allclose(out, expected, atol=1e-13)


def _step(base, end, groups, index, mode, height):
    """Exchange two adjacent signed lists, retaining every exterior chain."""
    left, right = groups[index:index+2]
    count = sum(len(g) for g in groups[:index])
    stop = count+len(left)+len(right)
    updated = groups[:index]+(right, left)+groups[index+2:]
    before, _ = _chain_basis(base, end, sum(groups, ()))
    after, _ = _chain_basis(base, end, sum(updated, ()))
    op = np.zeros((len(after), len(before)))
    cache = {}
    for col, word in enumerate(before):
        lo = word[count-1] if count else base
        hi = word[stop-1]
        if (lo, hi) not in cache:
            x, q = _chain_basis(lo, hi, left+right)
            y, v = _chain_basis(lo, hi, right+left)
            if mode == "mixed":
                move, _ = run_exchange(lo, hi, left, right)
            elif mode == "turn":
                move = _turn_first(lo, hi, sum(h for h, _ in left), right)
            else:
                assert mode == "complement"
                move = _dual_mixed(lo, hi, height, right, left).T
            cache[lo, hi] = x, y, v.T @ move @ q
        x, y, mat = cache[lo, hi]
        for i, mid in enumerate(y):
            row = after.index(word[:count]+mid+word[stop:])
            op[row, col] = mat[i, x.index(word[count:stop])]
    return updated, op


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("center", ("turn", "complement"))
def test_virtual_crossings_and_cleanup(sign, center):
    height, base, end = 3, (1,), (4, 2, 1)
    t, x, y = ((1, sign), (1, sign)), ((1, -1), (1, -1)), ((2, -1),)
    old, op = _step(base, end, (t, x, y), 1, center, height)
    source, q = _chain_basis(base, end, t+x+y)
    target, v = _chain_basis(base, end, t+y+x)
    assert len(source) and len(target)
    first, second = ("mixed", "mixed") if sign > 0 else ("turn", "complement")
    # The first V/V crossing turns X, the right group, using the reverse map.
    if sign > 0:
        groups, u = _step(base, end, (t, x, y), 0, first, height)
    else:
        groups = x, t, y
        _, inv = _step(base, end, groups, 0, first, height)
        u = inv.T
    groups, w = _step(base, end, groups, 1, second, height)
    groups, c = _step(base, end, groups, 0, center, height)
    assert groups == (y, x, t)
    _, back = _step(base, end, old, 0, second, height)
    if sign > 0:
        _, last = _step(base, end, (y, t, x), 1, first, height)
    else:
        _, inv = _step(base, end, groups, 1, first, height)
        last = inv.T
    actual = back.T @ last.T @ c @ w @ u
    np.testing.assert_allclose(actual, op, atol=2e-13)
    # Verify the full, unprojected destination including every off-seed row.
    from panel_swap import _adjacent
    literal = q
    for j in range(2):
        for index in reversed(range(2+j, 4+j)):
            literal = _adjacent(base, end)[index] @ literal
    np.testing.assert_allclose(v @ actual, literal, atol=2e-13)


@pytest.mark.parametrize("height,base,end,lengths", [
    (2, (), (2, 1), (2, 1)),  # C = +1, C* = 0.
    (3, (1,), (3, 2, 1), (2, 2, 1)),
    (3, (1,), (3, 2, 1), (3, 0, 2)),
    (3, (2, 1), (4, 3, 1), (1, 2, 2)),
    (4, (1,), (3, 2, 1, 1), (3, 2, 1)),
])
def test_grouped_transposition_shift(height, base, end, lengths):
    from panel_swap import _adjacent

    def complement(shape, k):
        w = max(base, default=0)+k
        return tuple(w-x for x in _padded(shape, height)[::-1] if x < w)

    def projected(lo, hi, sizes):
        chains, seed = _chain_basis(lo, hi, tuple((h, -1) for h in sizes))
        assert chains
        generators = _adjacent(lo, hi)
        groups = [i for i, size in enumerate(sizes) for _ in range(size)]
        sums = {(i, j): np.zeros((len(chains),)*2)
                for i in range(len(sizes)) for j in range(i, len(sizes))}
        for a, i in enumerate(groups):
            for b in range(a+1, len(groups)):
                out = seed
                for pos in (*range(a, b), *range(b-2, a-1, -1)):
                    out = generators[pos] @ out
                sums[i, groups[b]] += seed.T @ out
        return chains, sums

    before, old = projected(base, end, lengths)
    dual = tuple(height-h for h in lengths)
    after, new = projected(complement(base, 0), complement(end, len(lengths)), dual)
    indices = [after.index(tuple(complement(y, k) for k, y in enumerate(x, 1)))
               for x in before]
    eye = np.eye(len(before))
    total = 0
    for (i, j), block in old.items():
        h, k = lengths[i], lengths[j]
        delta = (height-h-k if i != j else
                 (h*(h-1)-dual[i]*(dual[i]-1))//2)
        np.testing.assert_allclose(new[i, j][np.ix_(indices, indices)],
                                   block+delta*eye, atol=2e-13)
        total += delta
    np.testing.assert_allclose(sum(new.values())[np.ix_(indices, indices)],
                               sum(old.values())+total*eye, atol=2e-13)


def test_bounded_frame_balance_and_all_pass_charges():
    # Include the boxed-action threshold and the boundary where the virtual
    # list is skipped. Integer rounding of G affects absolute constants.
    for k in (64, 4096, 262144):
        for u in (k**(2/3), k**.8, k, k**1.25, k**1.7, k**2):
            m = max(k, u)
            q = k**.5*m*u**.25
            assert m**1.5 <= q*(1+1e-12)
            action = k**.5*m**1.25 if u >= k else k**(1/3)*m**(4/3)
            assert action <= q*(1+1e-12)
            assert np.isclose(k**2/m*q, k**2.5*u**.25)
            threshold = (m/k)**.5/u**.25
            for z in (1, .125, threshold, min(2*threshold, 1), threshold/2):
                product = (u*m)**.5*z
                if z <= threshold:
                    assert k*product <= q*(1+1e-12)
                    continue
                g = 2
                while g < u**.5*z:
                    g *= 2
                assert k*g <= 2*q
                central = k/g+(m*k/g)**.5
                assert product*central <= 2*q
                levels = [2**j for j in range(g.bit_length()-1)]
                weight = sum(t*(k/t+(m*k/t)**.5) for t in levels)
                assert (m/z)**.5*weight <= (len(levels)+4)*q


@pytest.mark.parametrize("height,base,end,lengths,n", [
    (3, (1,), (3, 3, 1), (2, 1), 3),
    (3, (1,), (3, 2, 2), (3, 1), 2),
    (3, (1,), (3, 2, 1), (0, 3), 2),
    (2, (), (4, 2), (1, 1, 1), 3),
])
def test_moving_endpoint_from_sparse_records(height, base, end, lengths, n):
    a, word = tuple((h, -1) for h in lengths), ((1, -1),)*n
    lo, hi = np.array(_padded(base, height)), np.array(_padded(end, height))
    for old in (True, False):
        source, _ = _chain_basis(base, end, a+word if old else word+a)
        assert source
        for chain in source:
            path = np.array([_padded(s, height) for s in (base,)+chain])
            edges = np.diff(path, axis=0)
            dense = edges[:len(a)] if old else edges[n:]
            ordinary = edges[len(a):] if old else edges[:n]
            omitted = [tuple(np.flatnonzero(row == 0)) for row in dense]
            rows = [int(row.argmax()) for row in ordinary]
            hits = np.bincount(rows, minlength=height)
            delta = len(a)-np.bincount([i for run in omitted for i in run],
                                       minlength=height)
            np.testing.assert_array_equal(lo+delta+hits, hi)
            if not old:
                nxt = hi-delta
                np.testing.assert_array_equal(nxt, path[n])
                np.testing.assert_array_equal(nxt-hits, lo)
            # Build only the selected intervals between coalesced holes.
            for run, row in zip(omitted, dense):
                bounds = (-1,)+run+(height,)
                kept = [(i+1, j) for i, j in zip(bounds, bounds[1:]) if i+1 < j]
                assert len(kept) <= len(run)+1
                assert [k for i, j in kept for k in range(i, j)] == list(np.flatnonzero(row))
