"""Finite checks for the randomized skew action and its good input block."""

from itertools import permutations
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from mixed_spin import gamma  # noqa: E402
from skew_unit import actions, legal_orders  # noqa: E402
from terminal_exchange import degree_blocks, schedule, shifted_layers  # noqa: E402


def _family(cells, shifted):
    n = len(cells)
    if not shifted:
        return {tuple(i-1 for i in s): u for s, u in actions(cells).items()}
    axes = gamma(n)
    result = {}
    for s in permutations(range(n)):
        spin = shifted_layers(cells, (0,)*n, s, 0, False)[0]
        pin = np.eye(len(axes[0]), dtype=complex)
        for _, j in schedule(s):
            pin = (axes[j+1]-axes[j]) @ pin / sqrt(2)
        result[s] = np.kron(spin, pin.conj())
    return result


@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("cells", [((0, 6), (1, 4), (2, 2)),
                                   ((0, 16), (1, 8), (2, 2))])
def test_twirl_with_coherences_and_exact_randomization(cells, shifted):
    matrices = _family(cells, shifted)
    orders = legal_orders(cells)
    n = len(cells)
    dim = len(next(iter(matrices.values())))
    rng = np.random.default_rng(412)
    v = rng.normal(size=dim) + 1j*rng.normal(size=dim)
    v /= np.linalg.norm(v)
    density = sum(np.outer(u @ v, (u @ v).conj()) for u in matrices.values()) / len(matrices)
    for g, u in matrices.items():
        np.testing.assert_allclose(u @ density @ u.conj().T, density, atol=1e-13)
        for pi, target in matrices.items():
            shifted_seed = tuple(g[pi.index(i)] for i in range(n))
            np.testing.assert_allclose(matrices[shifted_seed].conj().T @ u, target, atol=1e-13)
    p = np.diag(density).real.reshape(len(orders), -1).sum(axis=1)
    xs = [col-row for row, col in cells]
    for i, w in enumerate(orders):
        for j in range(n-1):
            other = w[:j]+w[j:j+2][::-1]+w[j+2:]
            x, y = xs[w[j]], xs[w[j+1]]
            a = 1/abs(x-y)
            if shifted:
                q, r = x*(x+1)/2, y*(y+1)/2
                a = sqrt(q+r)/abs(q-r)
            assert p[i]*(1-a) <= p[orders.index(other)]*(1+a)+1e-13


def test_amplification_after_one_sided_projection():
    cells = ((0, 400), (1, 6), (2, 4), (3, 3))
    tags = (1, 0, 0, 0)
    dest = (2, 3, 0, 1)
    orders = legal_orders(cells)
    good = np.diag([len({tags[i] for i in w[2:]}) == 2 for w in orders])
    assert 0 < np.trace(good) < len(orders)
    u = actions(cells)[tuple(i+1 for i in dest)]
    assert np.linalg.norm(u @ good-good @ u) > 0.1
    blocks = degree_blocks(cells, tags, dest, len(schedule(dest)))
    x = blocks.sum(axis=0) @ good / 2
    np.testing.assert_allclose(3*x-4*x @ x.T @ x, u @ good, atol=1e-13)


def _crossings(start, a, m):
    """Public padded slots. Use a faster-growing packet to stress subdivisions."""
    t = 1 << ((m.bit_length()-1)//2)
    for offset in reversed(range(0, a, t)):
        at = start+offset
        if m == 1:
            yield at, t, m
        else:
            for j in range(0, m//2, t):
                yield at+j, t, m
            yield from _crossings(at+m//2, t, m//2)


@pytest.mark.parametrize("cap", [1, 2, 4, 8, 16, 32])
def test_padded_schedule_keeps_enough_contiguous_right_wires(cap):
    events = list(_crossings(0, cap, cap))
    for left in range(cap+1):
        for right in range(cap+1):
            a = list(range(1, left+1)) + [0]*(cap-left)
            b = [0]*(cap-right) + list(range(-right, 0))
            wires = a+b
            for at, t, m in events:
                first = wires[at:at+t]
                second = wires[at+t:at+2*t]
                assert min(first) >= 0 and max(second) <= 0
                if min(second) < 0:
                    live = (x for x in wires[at+t:] if x)
                    for _ in range(max(1, m//2)):
                        assert next(live) < 0
                wires[at:at+2*t] = second+first
            assert wires == b+a


@pytest.mark.parametrize("cells", [
    ((0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)),
    ((0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)),
    ((0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 2)),
])
def test_content_probability_after_conditioning_both_ends(cells):
    """Exhaustively expose a prefix or suffix of a non-antichain."""
    orders = legal_orders(cells)
    xs = [j-i for i, j in cells]
    assert len(set(xs)) < len(xs)
    for reverse in (False, True):
        for k in range(len(cells)):
            groups = {}
            for order in orders:
                word = order[::-1] if reverse else order
                groups.setdefault(word[:k], []).append(word[k:])
            for words in groups.values():
                remaining = words[0]
                for x in {xs[i] for i in remaining}:
                    matches = [i for i in remaining if xs[i] == x]
                    anchor = (max if reverse else min)(cells[i] for i in matches)
                    sign = -1 if reverse else 1
                    size = sum(all(sign*(a-b) >= 0 for a, b in zip(cells[i], anchor))
                               for i in remaining)
                    hits = sum(xs[w[0]] == x for w in words)
                    assert hits*len(remaining) <= size*len(words)


def _profile_chain(shape):
    d = sum(i <= size for i, size in enumerate(shape, 1))
    letters = [(size, 1) for size in shape[:d]]
    letters += [(sum(size >= j for size in shape[d:]), -1) for j in range(1, d+1)]
    letters.sort()
    chain = []
    for end in range(1, len(letters)+1):
        rows = sorted((size for size, sign in letters[:end] if sign > 0), reverse=True)
        cols = [size for size, sign in letters[:end] if sign < 0]
        rows.extend(sum(c >= j for c in cols) for j in range(1, max(cols, default=0)+1))
        chain.append(tuple(rows))
    assert chain[-1] == shape
    return tuple(letters), tuple(chain)


def _pair_word(y, z, signs):
    f = 0
    for j, b in enumerate(z):
        for i, a in enumerate(z[:j]):
            f += int(y[i] == y[j] and signs[y[i]] < 0 and a > b)
            f += int(a == b == 1 and y[i] > y[j])
    return tuple(2*i+j for i, j in zip(y, z)), (-1)**f


@pytest.mark.parametrize("shape,r", [((3, 1), 2), ((2, 2), 2), ((2, 1, 1), 1),
                                     ((2, 2, 1), 2)])
def test_straight_hook_transform_isometric_and_intertwining(shape, r):
    from itertools import combinations
    from hook_recursion import forward, inverse
    from streaming_induction import tableaux, young_generator

    runs, chain = _profile_chain(shape)
    n = sum(shape)
    masks = [tuple(int(i in c) for i in range(n)) for c in combinations(range(n), r)]
    signs = tuple(s for _, s in runs)
    paired = tuple(sign*(-1)**bit for sign in signs for bit in [0, 1])
    cols = {}
    for p, tab in enumerate(tableaux(shape)):
        for y, amp in inverse(runs, chain, tab).items():
            for j, z in enumerate(masks):
                yz, phase = _pair_word(y, z, signs)
                for (copy, q), val in forward(yz, paired).items():
                    shape_out = copy[-1]
                    block = cols.setdefault(copy, np.zeros((len(tableaux(shape_out)),
                                                            len(tableaux(shape))*len(masks))))
                    block[tableaux(shape_out).index(q), p*len(masks)+j] += phase*amp*val
    m = np.vstack(list(cols.values()))
    np.testing.assert_allclose(m.T @ m, np.eye(m.shape[1]), atol=1e-12)
    for i in range(n-1):
        exterior = np.zeros((len(masks), len(masks)))
        for j, z in enumerate(masks):
            other = z[:i]+z[i:i+2][::-1]+z[i+2:]
            exterior[masks.index(other), j] = (-1)**(z[i]*z[i+1])
        step = np.kron(young_generator(shape, i+1), exterior)
        for copy, block in cols.items():
            np.testing.assert_allclose(block @ step,
                                       young_generator(copy[-1], i+1) @ block,
                                       atol=2e-12)


def _core_columns(core, runs):
    from collections import defaultdict
    from pieri_stream import stream_column
    from streaming_induction import tableaux

    letters = (0,)*sum(core)+tuple(j for j, (size, _) in enumerate(runs, 1)
                                   for _ in range(size))
    basis = [(w, p) for w in sorted(set(permutations(letters))) for p in tableaux(core)]
    blocks = {}
    for j, (w, p) in enumerate(basis):
        state = {((), p): 1.}
        for label, (_, sign) in enumerate(runs, 1):
            prefix = tuple(x for x in w if x <= label)
            mask = tuple(i for i, x in enumerate(prefix, 1) if x == label)
            new = defaultdict(float)
            for (chain, old), a in state.items():
                for (shape, q), b in stream_column(old, mask, sign).items():
                    new[chain+(shape,), q] += a*b
            state = new
        for (chain, q), a in state.items():
            tabs = tableaux(chain[-1])
            block = blocks.setdefault(chain, np.zeros((len(tabs), len(basis))))
            block[tabs.index(q), j] += a
    return basis, blocks


@pytest.mark.parametrize("core,runs", [
    ((2, 1), ((1, 1), (1, -1))),
    ((2, 1), ((2, -1), (1, 1))),
    ((2,), ((0, 1), (1, -1), (1, 1), (1, -1))),
])
def test_mixed_word_transform_with_nonscalar_core(core, runs):
    from streaming_induction import tableaux, young_generator

    basis, blocks = _core_columns(core, runs)
    index = {key: j for j, key in enumerate(basis)}
    m = np.vstack(list(blocks.values()))
    np.testing.assert_allclose(m.T @ m, np.eye(len(basis)), atol=3e-12)
    core_tabs = tableaux(core)
    for i in range(len(basis[0][0])-1):
        gen = np.zeros((len(basis), len(basis)))
        for j, (word, tab) in enumerate(basis):
            a, b = word[i:i+2]
            if a != b:
                target = word[:i]+(b, a)+word[i+2:]
                gen[index[target, tab], j] = 1
            elif a:
                gen[j, j] = runs[a-1][1]
            else:
                rank = 1+word[:i].count(0)
                op = young_generator(core, rank)
                for p, other in enumerate(core_tabs):
                    gen[index[word, other], j] = op[p, core_tabs.index(tab)]
        for chain, block in blocks.items():
            np.testing.assert_allclose(block @ gen, young_generator(chain[-1], i+1) @ block,
                                       atol=3e-12)


def test_core_sign_pairing_including_interleaved_zeros():
    from itertools import product

    signs = (1, -1, 1)
    for y in set(permutations((0, 0, 1, 1, 2))):
        for z in product(range(2), repeat=len(y)):
            paired, phase = _pair_word(y, z, signs)
            for j in range(len(y)-1):
                y2 = y[:j]+y[j:j+2][::-1]+y[j+2:]
                z2 = z[:j]+z[j:j+2][::-1]+z[j+2:]
                _, phase2 = _pair_word(y2, z2, signs)
                old = (-1)**(z[j]*z[j+1])
                if y[j] == y[j+1]:
                    old *= signs[y[j]]
                if y[j] == y[j+1] == 0:
                    new = (-1)**(z[j]*z[j+1])
                elif paired[j] == paired[j+1]:
                    new = signs[y[j]]*(-1)**z[j]
                else:
                    new = 1
                assert phase2*old == phase*new
