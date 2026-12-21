"""The exchange pulse model. No gate-efficient implementation is assumed."""

from itertools import combinations
from math import log2, pi

import numpy as np
import pytest

from experiments.content_pulses import (
    hadamard_majority, phase_parameters, readout_blocks, return_amplitude, timed_rectangle,
)
from experiments.one_sided import irreducible_frames
from experiments.streaming_induction import tableau_contents, tableaux
from experiments.tableau_reset import (
    Move, contents, cut, exchange, pair_sum, physical_reset, sign_of_sum, words_and_generators,
)


@pytest.mark.parametrize("d", (1, 2, 3, 4, 7, 8, 13, 21, 32, 55))
def test_timing_and_cut_endpoints(d):
    a = tuple((i+d, j) for i in range(1, d+1) for j in range(1, d+1))
    b = tuple((i, j+d) for i in range(1, d+1) for j in range(1, d+1))
    grid = timed_rectangle(d*d, a, b, d)
    done = {}
    for event in grid:
        for key in [(event.i-1, event.j), (event.i, event.j-1)]:
            if min(key) >= 0:
                assert done[key] <= event.start
        done[event.i, event.j] = event.stop
        assert event.prefix < event.left <= event.middle <= event.right < event.last
        size = max(event.left-event.prefix, event.last-event.right)
        assert 1 <= (event.stop-event.start)*size < 2
    assert max(done.values()) < 24*(1+log2(d))
    # Overlapping events must use disjoint added chunks and have nested supports.
    if d <= 7:
        for x, y in combinations(grid, 2):
            if x.stop <= y.start:
                continue
            a0, a1, a2 = x.cuts()
            b0, b1, b2 = y.cuts()
            assert set(a0+a1+a2) <= set(b0) or set(b0+b1+b2) <= set(a0)


@pytest.mark.parametrize("n", (8, 18, 47, 101, 257))
def test_short_time_resolution(n):
    for gap in range(2, n+1):
        m, length = phase_parameters(n, gap)
        assert length & (length-1) == 0 and length <= m
        assert return_amplitude(n, gap, 0) == 1
        assert (length-1)*gap/m < 16
        for delta in (gap, gap+1, -gap, -gap-2, 2*n*n):
            assert abs(return_amplitude(n, gap, delta)) < 1/15


@pytest.mark.parametrize("content", [(-1, -1, 1, 1), (-1, -1, 1, 1, 2, 2), (-2, -1, 1, 2)])
def test_phase_readout_and_physical_reset(content):
    words, ops = words_and_generators(content)
    blocks = readout_blocks(ops)
    frames = irreducible_frames(len(content), ops, seed=95)
    assert len(blocks) == sum(len(f) for f in frames.values())
    total = np.zeros((len(words), len(words)), dtype=complex)
    for shape, f in frames.items():
        for i, w in enumerate(tableaux(shape)):
            projected = blocks[tableau_contents(w)]
            np.testing.assert_allclose(projected, f[i].conj().T @ f[i], atol=1e-11)
            cleared = physical_reset(w, ops) @ projected
            row = tableaux(shape).index(tuple(sorted(w)))
            np.testing.assert_allclose(cleared, f[row].conj().T @ f[i], atol=1e-11)
            total += cleared.conj().T @ cleared
    np.testing.assert_allclose(total, np.eye(len(words)), atol=1e-11)


@pytest.mark.parametrize("b", [((1, 3),), ((1, 3), (2, 2))])
def test_ancilla_walk_sign(b):
    shape = (3, 2, 1)
    g = Move(3, ((3, 1),), b)
    u = exchange(shape, g)
    p = cut(shape, g.start, len(g.a), sum(contents(g.a)))
    q = u.T @ cut(shape, g.start, len(g.b), sum(contents(g.b))) @ u
    start = tableaux(shape).index((1, 1, 2, 3, 1, 2))
    signed = sign_of_sum(p, q)[:, start]
    for repeats in (1, 5, 9, 21):
        actual = hadamard_majority(p, q, repeats)[:, start]
        # Includes all leakage, by comparison with the ideal clean column.
        assert 2-2*actual @ signed <= 4*(1-g.probability)**(repeats/2)+1e-13


def test_each_old_wire_sees_a_phase_in_the_natural_module():
    # Work in the one-mark natural representation. Its trivial and standard
    # summands embed in the positive prefix with the full equal counts.
    for p in (3, 5, 7):
        n = p*p
        old = n-p
        ops = tuple(np.eye(n)[[i+1 if i == k else i-1 if i == k+1 else i
                              for i in range(n)]] for k in range(n-1))
        h = pair_sum(ops, tuple(range(n)))-pair_sum(ops, tuple(range(old)))
        scalar = n*(n-1)//2-old*(old-1)//2
        for x, y in combinations(range(old), 2):
            v = np.eye(n)[x]-np.eye(n)[y]
            np.testing.assert_allclose(h @ v, (scalar-p)*v)
        assert abs(np.exp(-1j*pi*p/p)+1) < 1e-13


@pytest.mark.parametrize("n", (2, 3, 4, 5))
def test_pulses_through_the_two_index_decoder(n):
    from itertools import permutations

    from experiments.content_pulses import word_extractor
    from experiments.one_sided import decode
    from experiments.seed_both import reference

    content = tuple(range(1, n+1))
    blocks = word_extractor(content)
    group = tuple(permutations(range(n)))
    inv = [group.index(tuple(np.argsort(g))) for g in group]
    left = {s: f[:, :, inv] for s, f in blocks.items()}
    np.testing.assert_allclose(decode(n, left), reference(n), atol=1e-11)
