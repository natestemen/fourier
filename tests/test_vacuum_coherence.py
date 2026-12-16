"""Test uniform tail laws, radial translation, noise packing and its limits."""
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from fourier_extension import extension  # noqa: E402
from plancherel_path import dim, shapes  # noqa: E402
from streaming_induction import shape_of_word, tableaux  # noqa: E402
from vacuum_coherence import (  # noqa: E402
    embedding, fourier, hits, level_size, noise_constant, pad, rectified_law,
    rectified_masks, wide_witness,
)
from young_subgroup_extension import lr_count  # noqa: E402


@pytest.mark.parametrize("r", range(1, 6))
def test_rectification_law_uniform_over_prefixes(r):
    desired = {w: Fraction(dim(tau), factorial(r)) for tau in shapes(r)
               for w in tableaux(tau)}
    for n in range(1, 6):
        for lam in shapes(n):
            joint = rectified_law(lam, r)
            marginal = defaultdict(Fraction)
            for (nu, w), prob in joint.items():
                marginal[w] += prob
                tau = shape_of_word(w)
                assert prob == Fraction(lr_count(lam, tau, nu)*dim(nu)*factorial(n),
                                        dim(lam)*factorial(n+r))
            assert marginal == desired


@pytest.mark.parametrize("j", (0, 1))
def test_rotated_suffix_marginals_and_radial_compression(j):
    n, r = 2, 4
    v, _ = embedding(n, pad(r, j))
    if j == 0:
        np.testing.assert_allclose(v, extension(n, n+r), atol=1e-13)
    else:
        assert np.linalg.norm(v-extension(n, n+r)) > 1
    for tau in shapes(r):
        for w in tableaux(tau):
            want = np.eye(factorial(n))*dim(tau)/factorial(r)
            for mask in rectified_masks(n, r, w):
                np.testing.assert_allclose(v[mask].T @ v[mask], want, atol=1e-13)
    a = np.array([0.17, -0.46])
    coeff = a[[hits(g) for g in permutations(range(n+r))]]
    b = fourier(n+r).T @ v
    actual = b.T @ (coeff[:, None]*b)
    np.testing.assert_allclose(actual, a[j]*np.eye(factorial(n)), atol=1e-13)


@pytest.mark.parametrize("n", (2, 4, 6, 8))
def test_level_counts(n):
    counts = defaultdict(int)
    for g in permutations(range(n)):
        counts[hits(g)] += 1
    assert counts == {t: level_size(n, t) for t in range(n//4+1)}


@pytest.mark.parametrize("n,r", ((2, 4), (4, 2)))
def test_sharp_invariant_rank_one_noise(n, r):
    for j in range(r//4+1):
        v, _ = embedding(n, pad(r, j))
        bound, best = noise_constant(n, r, j)
        for t in range(n//4+1):
            mask = np.array([hits(g) == j+t for g in permutations(range(n+r))])
            state = fourier(n+r) @ mask / np.sqrt(mask.sum())
            norm = np.linalg.norm(v.T @ state)**2
            assert norm <= float(bound) + 1e-14
            if t == best:
                assert abs(norm-float(bound)) < 1e-14


def test_location_of_the_worst_level():
    for r in range(2, 82, 2):
        for n in range(2, r+1, 2):
            for j in range(r//4+1):
                _, t = noise_constant(n, r, j)
                assert abs(t-j*n/r) <= 2


def test_symmetry_and_small_column_error_do_not_suffice():
    bad_mass, col, (ideal, damaged) = wide_witness(4, 2, 0)
    assert 0 < bad_mass < 1
    assert max(col) <= 2*np.sqrt(bad_mass) + 1e-13
    assert abs(np.linalg.norm(ideal)-1) < 1e-13
    assert np.linalg.norm(damaged) < 1e-13


@pytest.mark.parametrize("n,m", ((2, 3), (2, 4), (3, 4)))
def test_padded_split_marginal_bound_and_its_saturation(n, m):
    from vacuum_coherence import padded_split, report_character
    split = padded_split(n, m)
    flat = split.reshape(-1, factorial(n))
    np.testing.assert_allclose(flat.T @ flat, np.eye(factorial(n)), atol=1e-13)
    ratio = factorial(n)/factorial(m)
    # A uniform rank-one error attains the one-factor bound.
    uniform = np.ones(factorial(m))/np.sqrt(factorial(m))
    disturbed = np.einsum('x,xyi->yi', uniform, split)
    assert abs(np.linalg.norm(disturbed, 2)**2 - ratio) < 1e-14
    reference = np.eye(factorial(m))
    expected = np.diag([(-1)**g[0] for g in permutations(range(n))])
    np.testing.assert_allclose(report_character(split, reference), expected, atol=1e-13)
    rng = np.random.default_rng(77+n+m)
    for _ in range(3):
        direction = rng.normal(size=len(reference)) + 1j*rng.normal(size=len(reference))
        direction /= np.linalg.norm(direction)
        actual = reference+(np.exp(0.1j)-1)*np.outer(direction, direction.conj())
        error = np.linalg.norm(report_character(split, actual)-expected, 2)
        assert error <= 4*np.sqrt(ratio)*np.linalg.norm(actual-reference) + 1e-13


@pytest.mark.parametrize("j", (0, 1))
def test_column_variance_bound_without_invariance(j):
    # Different phases within a shell break invariance but keep scores radial.
    n, r = 2, 4
    rng = np.random.default_rng(11+j)
    group = list(permutations(range(n+r)))
    scores = np.array([(-1)**hits(g) for g in group])
    unit = np.exp(1j*rng.normal(size=len(group)))/np.sqrt(len(group))
    a = 0.9*scores + 0.1/len(group)
    _, indices = embedding(n, pad(r, j))
    deviation = 0.1*(np.outer(unit[indices], unit[indices].conj()) -
                     np.eye(len(indices))/len(group))
    bound = float(noise_constant(n, r, j)[0]) * np.sum(1-a*a)
    assert np.linalg.norm(deviation, 2)**2 <= bound
