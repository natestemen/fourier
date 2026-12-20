"""Check the compact carry's ladder operators in explicit site coordinates."""

from collections import defaultdict
from functools import cache
from itertools import combinations_with_replacement, permutations, product
from math import comb, prod, sqrt

import numpy as np
import pytest


@cache
def signed_words(modes):
    """A pair of binary letters is 2u+v. Add four for a blade position."""
    words = set(permutations(modes))
    result = {}
    for w in words:
        inv = sum(a > b >= 4 for i, a in enumerate(w) for b in w[i+1:])
        result[w] = (-1)**inv / sqrt(len(words))
    return result


def compare(a, b):
    assert all(abs(a.get(w, 0)-b.get(w, 0)) < 1e-12 for w in a.keys() | b.keys())


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_end_split_and_left_right_clifford_products(n):
    for modes in combinations_with_replacement(range(8), n):
        if any(modes.count(i) > 1 for i in range(4, 8)):
            continue
        state = signed_words(modes)
        # Split off the final site, including the sign of moving it to the end.
        for mode in set(modes):
            actual = {w[:-1]: z for w, z in state.items() if w[-1] == mode}
            rest = list(modes)
            rest.remove(mode)
            sign = (-1)**sum(j > mode >= 4 for j in rest)
            scale = sign*sqrt(modes.count(mode)/n)
            compare(actual, {w: scale*z for w, z in signed_words(tuple(rest)).items()})
        # Compare diagonal Q on either alphabet. On words it toggles a site,
        # with one sign per Clifford factor crossed on the chosen side.
        for right, color in product([False, True], range(2)):
            actual, expected = defaultdict(float), defaultdict(float)
            for w, z in state.items():
                for i, a in enumerate(w):
                    if (a >> (1-int(right))) % 2 != color:
                        continue
                    crossed = w[i+1:] if right else w[:i]
                    sign = (-1)**sum(x >= 4 for x in crossed)
                    actual[w[:i]+(a ^ 4,)+w[i+1:]] += sign*z
            for j in range(4):
                if (j >> (1-int(right))) % 2 != color:
                    continue
                occupied = j+4 in modes
                if not occupied and j not in modes:
                    continue
                out = list(modes)
                out.remove(j+4 if occupied else j)
                out.append(j if occupied else j+4)
                sign = (-1)**sum(4 <= x < j+4 for x in modes)
                if right:
                    sign *= (-1)**(sum(x >= 4 for x in modes)+occupied)
                scale = sign*sqrt(modes.count(j)+occupied)
                for w, z in signed_words(tuple(sorted(out))).items():
                    expected[w] += scale*z
            compare(actual, expected)


def binary_edges(shape, x):
    """Usual spin addition, x is magnetic number plus old spin."""
    a, b = shape
    t = a-b
    yield 0, (a+1, b), x+1, sqrt((x+1)/(t+1))
    yield 1, (a+1, b), x, sqrt((t-x+1)/(t+1))
    if x < t:
        yield 0, (a, b+1), x, -sqrt((t-x)/(t+1))
    if x > 0:
        yield 1, (a, b+1), x-1, sqrt(x/(t+1))


@cache
def schur(n):
    """One vector per binary Schur label, retaining the entire Specht path."""
    if n == 0:
        return {(((0, 0),), 0): np.ones(1)}
    out = defaultdict(lambda: np.zeros(2**n))
    for (path, x), column in schur(n-1).items():
        for letter, tau, y, scalar in binary_edges(path[-1], x):
            out[path+(tau,), y][letter::2] += scalar*column
    return out


def dimension(tau):
    a, b = tau
    return comb(a+b, b)*(a-b+1)//(a+1)


@cache
def boson_bell(n):
    pairs = defaultdict(lambda: np.zeros((2**n, 2**n)))
    columns = schur(n)
    for (path, x), col in columns.items():
        tau = path[-1]
        for y in range(tau[0]-tau[1]+1):
            pairs[tau, x, y] += np.outer(col, columns[path, y])/sqrt(dimension(tau))
    return pairs


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_weighted_pair_annihilation_against_schur_bell(n):
    # Use the hook product of (12) and two independent reduced CG transitions.
    predicted = defaultdict(lambda: np.zeros((2**n, 2**n)))
    for (old, x, y), bell in boson_bell(n-1).items():
        for u, tau, i, cu in binary_edges(old, x):
            r = 0 if tau[0] > old[0] else 1
            hook = (tau[r]+1-r)*prod(1-1/(tau[r]-z+j-r)
                                     for j, z in enumerate(tau) if j != r)
            for v, shape, j, cv in binary_edges(old, y):
                if shape == tau:
                    predicted[tau, i, j][u::2, v::2] += sqrt(hook)*cu*cv*bell
    # The matrices are indexed by the two words. Their low bits identify
    # the loose pair, so a literal last-site split just reads the entries.
    expected = boson_bell(n)
    assert predicted.keys() == expected.keys()
    for key, bell in expected.items():
        np.testing.assert_allclose(predicted[key], sqrt(n)*bell, atol=1e-12)
