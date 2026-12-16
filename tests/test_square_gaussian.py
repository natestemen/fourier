"""Check the determinant witnesses against the compressed open-cell sweep."""

from itertools import permutations
from math import comb, factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from square_gaussian import (  # noqa: E402
    col_framed, col_singleton, complement_and_frame, complement_sign, cycle_count,
    frame_sign, grid_column,
    laplace_certificate, split_permutation_state, triple_chain, triple_permutation,
)


@pytest.mark.parametrize("r", [2, 3, 4])
def test_hodge_and_forced_frame_all_columns(r):
    for p, first in ((0, False), (1, False), (1, True), (r, False), (r, True)):
        columns = []
        for pi in permutations(range(r)):
            predicted = {complement_and_frame(pair, p, first=first):
                         frame_sign(r, p)*complement_sign((1,)*r, r, pair[0][-1])*x
                         for pair, x in col_singleton(pi).items()}
            actual = col_framed(pi, p, first=first)
            assert max(abs(predicted.get(k, 0)-actual.get(k, 0))
                       for k in actual.keys() | predicted.keys()) < 2e-13
            columns.append(actual)
        labels = set().union(*(c.keys() for c in columns))
        mat = np.array([[c.get(z, 0) for c in columns] for z in labels])
        assert len(labels) == factorial(r)
        np.testing.assert_allclose(mat.T @ mat, np.eye(len(mat)), atol=2e-13)
        assert np.any(np.all(np.abs(mat**2 - 1/factorial(r)) < 1e-13, axis=1))


@pytest.mark.parametrize("p,q", [(1, 3), (2, 3), (3, 2), (3, 3)])
def test_signed_hodge_all_binary_tables(p, q):
    def sweep(table):
        v = tuple((sum(row), -1) for row in table)
        h = tuple((sum(col), 1) for col in zip(*table))
        return grid_column(table, v, h)

    def rotate(shape, width, height):
        return tuple(width-x for x in reversed(shape+(0,)*(height-len(shape)))
                     if x < width)

    for mask in range(1 << (p*q)):
        tab = tuple(tuple((mask >> (i*q+j)) & 1 for j in range(q)) for i in range(p))
        other = tuple(tuple(1-x for x in row) for row in tab)
        predicted = {}
        for (a, b), x in sweep(tab).items():
            v = tuple(rotate(s, i, q) for i, s in enumerate(a, 1))
            h = tuple(rotate(s, p, j) for j, s in enumerate(b, 1))
            predicted[v, h] = complement_sign(tuple(map(sum, tab)), q, a[-1])*x
        actual = sweep(other)
        assert max(abs(predicted.get(k, 0)-actual.get(k, 0))
                   for k in actual.keys() | predicted.keys()) < 2e-13


@pytest.mark.parametrize("k", [1, 2, 3])
def test_cycle_coefficient_in_actual_open_square(k):
    r = 3*k
    chain = triple_chain(k)
    target = complement_and_frame((chain, chain), r)
    identity = tuple(range(r))
    normal = abs(col_framed(identity, r, target=target)[target])
    assert normal > 0
    # Vary both permutations, including noncommuting pairs for k=3.
    for sigma in permutations(range(k)):
        for tau in permutations(range(k)):
            pi = triple_permutation(sigma, tau)
            actual = abs(col_framed(pi, r, target=target)[target])/normal
            assert actual == pytest.approx(3.**(cycle_count(sigma, tau)-k), abs=1e-13)


def test_trace_rank_witness_and_threshold():
    for k in range(1, 6):
        group = tuple(permutations(range(k)))
        mat = np.array([[9**cycle_count(g, h) for h in group] for g in group],
                       dtype=np.int64)
        assert int(np.trace(mat)) == factorial(k)*9**k
        assert int((mat*mat).sum()) == factorial(k)**2 * comb(k+80, 80)
    lo, hi = laplace_certificate(336)
    assert lo < hi
    lo, hi = laplace_certificate(337)
    assert lo > hi


def test_exterior_split_with_arbitrary_table_phases():
    rng = np.random.default_rng(8071)
    for r in (2, 3, 4):
        c = comb(r, r//2)
        for phases in [np.ones(factorial(r)), np.exp(2j*np.pi*rng.random(factorial(r)))]:
            a = split_permutation_state(r, r//2, phases)
            squared = np.linalg.svd(a, compute_uv=False)**2
            assert np.sum(squared) == pytest.approx(1)
            assert np.max(squared) <= 1/c**2 + 1e-13
            assert np.sum(squared[:c]) <= 1/c + 1e-13


@pytest.mark.parametrize("r,p", [(2, 2), (3, 1)])
def test_signed_frame_on_arbitrary_core_including_odd_mass(r, p):
    from square_gaussian import col_core

    for mask in range(1 << (r*r)):
        holes = tuple(tuple((mask >> (i*r+j)) & 1 for j in range(r)) for i in range(r))
        tab = tuple(tuple(1-x for x in row) for row in holes)
        rows = tuple(sum(row) for row in holes)
        v = tuple((m, -1) for m in rows)
        h = tuple((sum(col), 1) for col in zip(*holes))
        sign = frame_sign(r, p, r*r-mask.bit_count())
        hole_transform = grid_column(holes, v, h)
        for first in (True, False):
            predicted = {complement_and_frame(pair, p, first=first):
                         sign*complement_sign(rows, r, pair[0][-1])*x
                         for pair, x in hole_transform.items()}
            actual = col_core(tab, p, first=first)
            assert max(abs(predicted.get(k, 0)-actual.get(k, 0))
                       for k in actual.keys() | predicted.keys()) < 2e-13
