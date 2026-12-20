"""Local log coefficients from marked swaps, without differentiating a QFT."""

from functools import cache
from itertools import combinations, permutations
from math import cosh, factorial, sinh

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import hecke_barrier as hb


def comm(a, b):
    return a @ b-b @ a


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-13, rtol=0)


@cache
def swaps(n):
    """Ordinary generators, ascent signs and the two JM differences."""
    words = tuple(permutations(range(n)))
    index = {w: j for j, w in enumerate(words)}
    result = {}
    for left in (False, True):
        last = np.zeros((len(words), len(words)))
        for i in range(n-1):
            s, ascent = hb.regular(n, i, 0., left)
            next_jm = np.zeros_like(s)
            for j, w in enumerate(words):
                for a in range(i+1):
                    b = i+1
                    if left:
                        a, b = sorted((w.index(a), w.index(b)))
                    next_jm[index[hb.swap(w, a, b)], j] += 1
            result[left, i] = (s, ascent, next_jm-last)
            last = next_jm
    return result


def marked(degree, lower, s, ascent, jm):
    """Coefficient of b - exp(ad_G) r up to order three."""
    if degree == 1:
        return ascent
    a = lower[0]
    if degree == 2:
        # The degree-two Young correction is (JM difference - s)/3.
        return jm/3+s/6+comm(a, ascent)/2
    assert degree == 3
    b = lower[1]
    return (ascent/6+comm(b, ascent)/2-comm(a, comm(b, s))/2
            +comm(a, comm(a, ascent))/3)


def solve_small(n, degree, lower):
    """Solve both sets of commutators by their conjugation Laplacian."""
    d = factorial(n)
    matrix = np.zeros((d*d, d*d))
    rhs = np.zeros((d, d))
    for s, ascent, jm in swaps(n).values():
        matrix += np.eye(d*d)-np.kron(s, s)
        rhs += marked(degree, lower, s, ascent, jm) @ s
    # The symmetric kernel is perpendicular to every skew solution.
    solution = np.linalg.lstsq(matrix, rhs.ravel(), rcond=1.e-12)[0].reshape(d, d)
    close(solution, -solution.T)
    return solution


def lift(c, r, n):
    """Sum all r-site insertions by literal sorting and permutation of ranks."""
    words = tuple(permutations(range(n)))
    index = {w: j for j, w in enumerate(words)}
    small = tuple(permutations(range(r)))
    small_index = {w: j for j, w in enumerate(small)}
    out = np.zeros((len(words), len(words)))
    for sites in combinations(range(n), r):
        for j, w in enumerate(words):
            values = sorted(w[a] for a in sites)
            pattern = tuple(values.index(w[a]) for a in sites)
            v = list(w)
            for ranks, entry in zip(small, c[:, small_index[pattern]], strict=True):
                for a, b in zip(sites, ranks, strict=True):
                    v[a] = values[b]
                out[index[tuple(v)], j] += entry
    return out


@cache
def constant(degree, r):
    assert 2 <= r <= degree+1
    lower = [coefficient(k, r) for k in range(1, degree)]
    result = solve_small(r, degree, lower)
    for j in range(2, r):
        result -= lift(constant(degree, j), j, r)
    return result


@cache
def coefficient(k, n):
    return sum(lift(constant(k, r), r, n) for r in range(2, min(n, k+1)+1))


@pytest.mark.parametrize("n", range(2, 6))
def test_marked_equations_on_both_sides(n):
    # At n=5 every coefficient is determined by strictly smaller alphabets.
    lower = []
    for k in range(1, 4):
        a = coefficient(k, n)
        close(a, -a.T)
        if k == 1:
            close(a, hb.tangent(n))
        for s, ascent, jm in swaps(n).values():
            close(comm(a, s), marked(k, lower, s, ascent, jm))
        lower.append(a)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_truncated_exponential_and_residual(n):
    eye = np.eye(factorial(n))
    f = hb.fourier(n, 0.)
    for t in (-.012, .006):
        actual = f.T @ hb.fourier(n, t)
        for k in (2, 3, 4):
            g = sum(t**j*coefficient(j, n) for j in range(1, k))
            v = expm(g)
            theta = abs(n*t)
            assert np.linalg.norm(v-actual, 2) < n*theta**k
            u = actual @ v.T
            for (left, i), (s, _, _) in swaps(n).items():
                b = hb.young_in_group(n, i, t, left)
                r = (hb.regular(n, i, t, left)[0]-sinh(t)*eye)/cosh(t)
                residual = v @ r @ v.T-b
                assert np.linalg.norm(residual, 2) < theta**k/n
                close(comm(u, s), -u @ residual-comm(u, b-s))


@pytest.mark.parametrize("r", (2, 3))
def test_inversion_moves_a_general_local_matrix_to_the_other_side(r):
    n = 5
    rng = np.random.default_rng(108)
    c = rng.normal(size=(factorial(r), factorial(r)))

    def inversion(k):
        words = tuple(permutations(range(k)))
        return [words.index(tuple(np.argsort(w))) for w in words]

    i, j = inversion(n), inversion(r)
    close(lift(c, r, n)[np.ix_(i, i)], lift(c[np.ix_(j, j)], r, n))
