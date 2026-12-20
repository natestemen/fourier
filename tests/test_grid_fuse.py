"""Active-only seed changes, skew singleton columns, and grid-fusion charges."""

from functools import lru_cache
from itertools import combinations, permutations
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from induction_swaps import Ray, apply_cut, block, cuts, swaps_at_cut  # noqa: E402
import open_round  # noqa: E402
from panel_swap import _chain_basis, _units, direct_panel, run_exchange  # noqa: E402
from pieri_stream import contains  # noqa: E402
from streaming_induction import (  # noqa: E402
    added_row, partitions, tableau_contents, tableaux,
)
from strip_exchange import _paths  # noqa: E402
from strip_lift import representation  # noqa: E402


@lru_cache(maxsize=128)
def _active_exchange(base, end, virtual, real_size, sign):
    """The virtual runs stay compressed. Each active real irrep is turned."""
    a = sum(width for width, _ in virtual)
    if not a or not real_size:
        return np.eye(len(_paths(base, end)))
    result = np.zeros((len(_paths(base, end)),)*2)
    for runs, save, restore in _units(base, end, real_size, a, 0, sign > 0, 0):
        assert all(s == -sign for _, s in runs)
        mixed, leak = run_exchange(base, end, virtual, runs)
        assert leak == 0
        result += restore @ mixed @ save
    return result


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("base,end,parts,b", [
    ((1,), (4, 2, 1), (2, 1), 3),
    ((2, 1), (4, 3, 1), (1, 1), 3),
    ((2,), (4, 2, 1), (2,), 3),
    ((1,), (3, 2, 1), (1,), 4),
])
def test_one_sided_active_reseeding(base, end, parts, b, sign):
    virtual = tuple((h, sign) for h in parts)
    _, seed = _chain_basis(base, end, virtual+((1, sign),)*b)
    assert seed.shape[1]
    actual = _active_exchange(base, end, virtual, b, sign)
    # Compare on the complete output space, including all orthogonal leakage.
    expected = direct_panel(base, end, sum(parts), b)
    np.testing.assert_allclose(actual @ seed, expected @ seed, atol=1e-13)


@pytest.mark.parametrize("dual", (False, True))
def test_reseeded_both_open_exchanges(monkeypatch, dual):
    # Distinct run counts identify the two actual calls even with empty runs.
    # Reverse the second one by taking the adjoint of the A-then-B map.
    a, b = 2, 3

    @lru_cache(maxsize=None)
    def exchange(path, first, second, sign):
        assert sorted((first, second)) == [a, b]
        lo, hi = path[0], path[-1]
        runs = tuple((sum(y)-sum(x), sign) for x, y in zip(path, path[1:]))
        left, right = runs[:first], runs[first:]
        virtual, real = (left, right) if first == a else (right, left)
        size = sum(h for h, _ in real)
        op = _active_exchange(lo, hi, virtual, size, sign)
        if first == b:
            op = op.T
        before, seed = _chain_basis(lo, hi, runs)
        after, read = _chain_basis(lo, hi, right+left)
        out = op @ seed[:, before.index(path[1:])]
        coeff = read.T @ out
        np.testing.assert_allclose(read @ coeff, out, atol=2e-13)
        return tuple(((lo,)+word, value) for word, value in zip(after, coeff))

    monkeypatch.setattr(open_round, "_swap_runs", exchange)
    result = open_round.check((2, 1), (1, 1, 1), (3, 1), (3, 1),
                              ((1,), (2, 1), (3, 1)), dual=dual)
    assert result.shared_row_phase
    assert len(result.active_degrees) > 3
    assert result.leakage.shape[0]
    assert result.error < 2e-13


def test_nonconsecutive_active_branching():
    # Project the subgroup on arbitrary unmasked positions, including holes.
    shape = (3, 2)
    for kept in combinations(range(5), 3):
        for nu in map(tuple, partitions(3)):
            mat = np.zeros((len(tableaux(shape)),)*2)
            for g in permutations(range(1, 4)):
                perm = list(range(1, 6))
                for i, j in zip(kept, g):
                    perm[i] = kept[j-1]+1
                mat += np.trace(representation(nu, g))*representation(shape, tuple(perm))
            mat *= len(tableaux(nu))/factorial(3)
            assert (np.linalg.norm(mat) > 1e-12) == contains(shape, nu)


def _contents(path):
    return tuple(y[r-1]-r for x, y in zip(path, path[1:]) if x != y
                 for r in (added_row(x, y),))


@pytest.mark.parametrize("r,s", [
    ((3, 1), (2,)), ((4, 2, 1), (3, 1)), ((3, 2), (2, 1)),
    ((3, 2, 1), (2,)), ((2, 1), (2, 1)), ((3, 1), (2, 1, 1)),
])
def test_initial_old_box_as_external_column(r, s):
    d = 1+sum(r)-sum(s)
    start, end, target = open_round._grid((1,)*d, (1,), r, s)
    if not contains(r, s):
        # The x box lies outside R. It passes unchanged past every step.
        for col, (path, mask) in enumerate(start):
            assert not mask
            word = _contents(path[-2::-1])
            [(row, _)] = [(i, p) for i, (p, _) in enumerate(end)
                          if _contents(p[:0:-1]) == word]
            np.testing.assert_array_equal(target[:, col], np.eye(len(start))[row])
        return

    prefix = tableau_contents(tableaux(s)[0])
    offset = len(prefix)
    rays = tuple(Ray(offset+t, prefix+w, x) for _, w in _paths(s, r)
                 for t in range(d) for x in block(prefix+w[:t])[0])
    state = np.zeros((len(rays), len(start)))
    for col, (path, mask) in enumerate(start):
        w = _contents(path[-2::-1])
        if mask:
            t, y = mask.bit_length()-1, None
        else:
            y, = _contents(path[-2:])
            t = w.index(y)
            w = w[:t]+w[t+1:]
            assert y not in w[:t]
        xs, ys, matrix = block(prefix+w[:t])
        for i, x in enumerate(xs):
            state[rays.index(Ray(offset+t, prefix+w, x)), col] = matrix[i, ys.index(y)]
    for cut in cuts(offset, offset+d):
        state = apply_cut(state, swaps_at_cut(rays, *cut))
    recovered = np.zeros_like(target)
    for i, (t, w, x) in enumerate(rays):
        if x in w[t:]:
            np.testing.assert_allclose(state[i], 0, atol=2e-14)
            continue
        word = w[offset:t]+(x,)+w[t:]
        [(row, _)] = [(j, p) for j, (p, _) in enumerate(end)
                      if _contents(p[:0:-1]) == word]
        recovered[row] = state[i]
    np.testing.assert_allclose(recovered, target, atol=2e-14)


def test_interpolated_charges():
    for k in (16, 256, 4096, 65536):
        n = k*k
        for j in (k**.75, k, k**1.25, k**1.5, n):
            for h in (max(k, j), sqrt(j*n), n):
                m = min(h, (n*j**4)**.2)
                assert m >= k-1e-8
                r = sqrt(j/m)
                target = k*m*((j/n)**.2+(j*j/(n*h))**(1/6))
                assert sqrt(k)*m**1.25 <= target
                for x in (.01, .5, 1, 2, 100):
                    for y in (x, 2*x, 10*x, 100*x):
                        z = x/y
                        factor = (sqrt(m/n)/(r*z**1.5))**(1/3)
                        if factor >= 1:
                            assert k*m*r*z <= target
                            continue
                        c = k*factor
                        w, g = n/c, n*m/c**3
                        assert 1-1e-8 <= g <= w+1e-8
                        assert w <= g*c+1e-8
                        assert c*m*r*z <= target
                        runs = min(x*sqrt(m)+y*sqrt(j), sqrt(m)/x+sqrt(j)/y)
                        assert runs*g*c <= 2*target
