"""Independent comparisons for the bandwidth-restricted Fourier circuit."""

from fractions import Fraction as F
from itertools import permutations, product
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from bandwidth_qft import bandwidth, cells, class_bound, column, decode, insert, likelihood, offset_law
from seed_both import reference
from streaming_induction import addable_rows, add_row, fourier_basis, tableaux, young_transversal
from strip_lift import digits, extensions


@pytest.mark.parametrize("n,b", [(3, 1), (4, 2), (5, 1), (5, 2), (5, 4)])
def test_both_indices_and_amplitudes(n, b):
    full = reference(n)
    group = list(permutations(range(1, n+1)))
    ids = [i for i, g in enumerate(group) if bandwidth(g) <= b]
    for h in (1, 2, n):
        got = np.column_stack([column(group[i], b, h) for i in ids])
        np.testing.assert_allclose(got, full[:, ids], atol=3e-14, rtol=0)
        np.testing.assert_allclose(got.T @ got, np.eye(len(ids)), atol=4e-14, rtol=0)


@pytest.mark.parametrize("b", [1, 2, 3])
def test_prefix_and_every_batch(b):
    for g in permutations(range(1, 8)):
        if bandwidth(g) > b:
            continue
        code = digits(g)
        assert decode(code) == g
        for k, x in enumerate(g):
            assert code[k] == k + 1 - sum(v > x for v in g[max(0, k-2*b):k])
            for m in range(k+1):
                assert bandwidth(decode(code[m:k+1], m)) <= b
    # A test on each individual rank would accept this moving first letter.
    ranks = tuple(range(1, b+2))
    assert bandwidth(decode(ranks, 1)) == b+1


def test_all_swap_paths_have_short_memory():
    # Ignore Young legality entirely, permitting every possible skipped swap.
    b, n = 2, 8
    for ranks in product(range(b+1), repeat=n-b):
        code = tuple(k - r for k, r in enumerate(ranks, b+1))
        if bandwidth(decode(code, b)) > b:
            continue
        orders = {tuple(range(1, b+1))}
        for k, rank in enumerate(code, b+1):
            recent = set(range(1, b+1)) | set(range(k-2*b, k))
            assert all(set(order[-b:]) <= recent for order in orders)
            orders = {w + (k,) for w in orders}
            for i in range(k-2, rank-2, -1):
                orders |= {w[:i]+(w[i+1], w[i])+w[i+2:] for w in orders}


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_first_diagonal_signs_against_young_generators(b):
    # An independent matrix product including multiple far crossings.
    mu = (4, 2, 1)
    for row in addable_rows(mu):
        nu = add_row(mu, row)
        basis = tableaux(nu)
        positions = {cells(w): i for i, w in enumerate(basis)}
        for i in range(8-b, 9):
            matrix = young_transversal(nu, 8, i)
            for word in tableaux(mu):
                x = cells(word + (row,))[-1]
                old = cells(word)
                got = np.zeros(len(basis))
                for dest, value in insert(old, x, i, old[-b:], b).items():
                    got[positions[dest]] += value
                np.testing.assert_allclose(got, matrix[:, positions[old + (x,)]],
                                           atol=2e-14, rtol=0)


@pytest.mark.parametrize("b", [1, 2])
def test_tilt_clipped_and_unclipped(b):
    mu = (2, 1)
    clipped = set()
    for left in tableaux(mu):
        total = F()
        for _, path in extensions(mu, 4):
            for scale in (F(1, 10_000), 32):
                attempt, target, clip = likelihood(mu, left, path, b, scale=scale)
                assert 0 < clip <= 1 and attempt == target*clip
                clipped.add(clip < 1)
            total += target
        assert total == F(1, 4)
    assert clipped == {True, False}
    assert sum(offset_law(7, e) for e in range(-16, 17)) == 1


@pytest.mark.parametrize("n,b", [(4, 1), (5, 1), (5, 2), (6, 1)])
def test_coherent_density_bound(n, b):
    bound = float(class_bound(n, b))
    rng = np.random.default_rng(457)
    full = reference(n)
    basis = fourier_basis(n)
    ids = [i for i, g in enumerate(permutations(range(1, n+1))) if bandwidth(g) <= b]
    for amp in (np.ones(len(ids)), rng.normal(size=len(ids)) + 1j*rng.normal(size=len(ids))):
        psi = full[:, ids] @ (amp / np.linalg.norm(amp))
        mass = {}
        for (mu, _, _), p in zip(basis, abs(psi)**2, strict=True):
            mass[mu] = mass.get(mu, 0.0) + p
        moment = sum(p*p*factorial(n)/len(tableaux(mu))**2 for mu, p in mass.items())
        assert 1-1e-12 <= moment <= bound + 1e-12
