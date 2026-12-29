"""Independent finite certificates for the basis-gauge pinching bound."""

from itertools import permutations, product
from math import factorial

import numpy as np
import pytest


def mul(a, b):
    return tuple(a[i] for i in b)


def inv(a):
    return tuple(a.index(i) for i in range(len(a)))


def regular(group, s):
    index = {g: i for i, g in enumerate(group)}
    matrix = np.zeros((len(group),)*2)
    for i, x in enumerate(group):
        matrix[index[mul(x, s)], i] = 1
    return matrix


def action(group, s):
    index = {g: i for i, g in enumerate(group)}
    n = len(group)
    columns = [n*index[mul(y, inv(s))] + index[mul(x, s)]
               for x, y in product(group, repeat=2)]
    return np.eye(n*n)[:, columns]


def character_projectors(m, group):
    mats = [regular(group, s) for s in group]
    sign = lambda s: (-1)**sum(a>b for i, a in enumerate(s) for b in s[i+1:])
    chars = [(1, lambda s: 1), (1, sign)]
    if m == 3:
        chars += [(2, lambda s: sum(i == j for i, j in enumerate(s)) - 1)]
    return [(d, d * sum(char(s)*r for s, r in zip(group, mats)) / len(group))
            for d, char in chars]


@pytest.mark.parametrize("m", [2, 3])
def test_mean_square_and_equal_sector_diagonals(m):
    group = list(permutations(range(m)))
    n = len(group)
    average = sum(action(group, s) for s in group) / n
    spectral_square = np.zeros_like(average)
    for d, single in character_projectors(m, group):
        equal = np.kron(single, single)
        assert np.allclose(equal @ equal, equal)
        assert np.allclose(np.diag(equal), d**4 / n**2)
        spectral_square += equal / d**2
    assert np.allclose(average, average.T)
    assert np.allclose(average @ average, spectral_square)


@pytest.mark.parametrize("rule", ["constant", "one_vertex", "gauge", "random", "unique"])
def test_pinched_trace_distance_and_cell_quadratic_form(rule):
    group = list(permutations(range(3)))
    n = len(group)
    rng = np.random.default_rng(497)
    index = {g: i for i, g in enumerate(group)}
    phi = [rng.permutation(n) for _ in group]
    labels = []
    for x, y in product(group, repeat=2):
        g = mul(inv(x), y)
        labels.append({"constant": 0, "one_vertex": x[0], "unique": len(labels),
                       "gauge": phi[index[g]][index[x]],
                       "random": int(rng.integers(4))}[rule])
    labels = np.array(labels)
    cells = [np.flatnonzero(labels == v) for v in np.unique(labels)]
    if rule == "gauge":
        assert all(len(cell) == n for cell in cells)
    equal = labels[:, None] == labels[None, :]
    rows = [action(group, s) for s in group]
    count = []
    for unitary in rows:
        partial = unitary * equal
        assert np.allclose(partial @ partial.T, np.diag(partial.sum(axis=1)))
        surviving = partial.sum()/n**2
        delta = np.kron([[0,1],[1,0]], partial)/(2*n*n)
        trace_distance = sum(abs(np.linalg.eigvalsh(delta)))/2
        assert trace_distance == pytest.approx(surviving/2)
        count.append(surviving)
    average = sum(rows)/n
    total = 0.
    for cell in cells:
        v = np.zeros(n*n)
        v[cell] = 1/len(cell)**0.5
        form = v @ average @ v
        termwise = sum(np.linalg.norm(np.kron(p,p) @ v)**2 / d
                       for d,p in character_projectors(3, group))
        assert abs(form) <= termwise + 1e-12
        total += len(cell)*form/n**2
    assert total == pytest.approx(np.mean(count))


def test_nonasymptotic_gauge_bound_eventually_nonvacuous():
    # Compare fourth powers using only integers; use p(m) <= 2^(m-1)
    # rather than relying on a floating enumeration of partitions.
    m = 100
    t, r = m**2, m
    assert (t*m)**4 * 2**(m-1) * r < factorial(m)


def test_fourier_unordered_left_label_pinch_preserves_all_s3_states():
    group = list(permutations(range(3)))
    n = len(group)
    # A genuine regular QFT, using the 2-D subrepresentation of the natural
    # permutation representation orthogonal to the all-ones vector.
    std_basis = np.array([[1,-1,0],[1,1,-2]]).T / np.sqrt([2,6])
    fourier = np.empty((n,n))
    for k, g in enumerate(group):
        natural = np.eye(3)[:, g]
        std = std_basis.T @ natural @ std_basis
        fourier[:,k] = [1/np.sqrt(n), np.linalg.det(natural)/np.sqrt(n),
                         *(std.ravel()*np.sqrt(2/n))]
    assert np.allclose(fourier @ fourier.T, np.eye(n))
    # Standard-matrix rows are the left label; columns form its right index.
    left = [0,1,2,2,3,3]
    ordered = [(a,b) for a,b in product(left, repeat=2)]
    unordered = [tuple(sorted(pair)) for pair in ordered]
    def same(labels):
        return np.array([[a == b for b in labels] for a in labels])
    closed, too_fine = same(unordered), same(ordered)
    assert max(unordered.count(pair) for pair in set(unordered)) <= 2*n
    transform = np.kron(fourier, fourier)
    for s in group:
        u = transform @ action(group,s) @ transform.T
        hidden = np.eye(2*n*n) + np.kron([[0,1],[1,0]], u)
        # Allow all pairs of flips; pinch ONLY the two data registers.
        assert np.allclose(hidden * np.tile(closed, (2,2)), hidden)
        assert not np.allclose(hidden * np.tile(too_fine, (2,2)), hidden)
