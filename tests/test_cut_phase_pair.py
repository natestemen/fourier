"""Two scalar phases, including their common residual phase, in physical coordinates."""

from math import exp, isclose
from itertools import permutations

import numpy as np
import pytest

from experiments.content_pulses import readout_blocks
from experiments.cut_phase_pair import correct, log_loss, moments, phase_reset, phases
from experiments.one_sided import decode, irreducible_frames
from experiments.seed_both import reference
from experiments.streaming_induction import tableau_contents, tableaux
from experiments.tableau_reset import Move, chunks, words_and_generators


@pytest.mark.parametrize("p", [0.75, 0.82, 0.99, 1.])
def test_two_phases_return_positive_vector(p):
    a = np.array([1., 0.])
    b = np.sqrt([p, 1-p])
    u = correct(np.outer(a, a), np.outer(b, b), p)
    np.testing.assert_allclose(u @ a, b, atol=1e-14)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-14)
    assert abs(phases(p)[1].imag) > 0.5  # dropping the scalar changes phases


@pytest.mark.parametrize('d', (1, 3, 8, 17))
def test_all_pairs_from_shared_moments(d):
    a = tuple((i+d, j) for i in range(1, d+1) for j in range(1, d+1))
    b = tuple((i, j+d) for i in range(1, d+1) for j in range(1, d+1))
    left = chunks(a, lambda z: z[0]-z[1])
    right = chunks(b, lambda z: z[1]-z[0])
    # The inputs have integer distances. A single table per bin is reused.
    ma = [moments([x-y for x, y in g], 32) for g in left]
    mb = [moments([y-x for x, y in g], 32) for g in right]
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            estimate = exp(-log_loss(ma[i], mb[j]))
            assert isclose(estimate, Move(0, x, y).probability, abs_tol=2e-9, rel_tol=0.)


@pytest.mark.parametrize('content', [(-1, -1, 1, 1, 2, 2), (-2, -1, 1, 2, 3)])
def test_no_intermediate_readout_or_ancilla(content):
    _, ops = words_and_generators(content)
    n = len(content)
    readout = readout_blocks(ops)
    frames = irreducible_frames(n, ops, seed=573)
    full = {}
    for shape, f in frames.items():
        basis = tableaux(shape)
        row = basis.index(tuple(sorted(basis[0])))
        rows = []
        for i, w in enumerate(basis):
            out = phase_reset(w, ops) @ readout[tableau_contents(w)]
            np.testing.assert_allclose(out, f[row].conj().T @ f[i], atol=1e-11)
            rows.append(out)
        full[shape] = np.stack(rows)
    if len(set(content)) == n:
        group = tuple(permutations(range(n)))
        inv = [group.index(tuple(np.argsort(g))) for g in group]
        left = {s: f[:, :, inv] for s, f in full.items()}
        np.testing.assert_allclose(decode(n, left), reference(n), atol=1e-11)
