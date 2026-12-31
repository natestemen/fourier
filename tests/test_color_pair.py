"""Check the boundary functional by physical matrices, independent of the Haar chart."""

import numpy as np
import pytest

from experiments.color_pair import lift, schur, tracial_vector


@pytest.mark.parametrize('t,p', [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_coisometry_on_every_color_sector(t, p):
    masks, a, vectors = tracial_vector(t)
    basis = np.stack(list(vectors.values()))
    np.testing.assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=2e-12, rtol=0)
    assert abs(a @ a - schur((t,)*t, 2*t)) < 2e-12
    old, r, sectors = lift(t, p)
    rows = [masks.index(mask) for mask in old]
    np.testing.assert_allclose(np.einsum('k,kij->ij', a[rows], r), sum(sectors.values()),
                               atol=2e-12, rtol=0)
    for xi, proj in sectors.items():
        np.testing.assert_allclose(np.einsum('k,kij->ij', vectors[xi][rows], r)*schur(xi, t),
                                   proj, atol=2e-12, rtol=0)


@pytest.mark.parametrize('t', [1, 2])
def test_tracial_pair_plancherel(t):
    """Project the tensor by its actual quadratic Casimir, aggregating ties."""
    from collections import defaultdict
    from itertools import combinations, product
    from experiments.collective_reset import _closed, _margins

    n = 2*t
    q = (t,)*t
    old, a, _ = tracial_vector(t)
    basis = [sum(1 << (i*n+j) for i, line in enumerate(lines) for j in line)
             for lines in product(combinations(range(n), t), repeat=t)]
    pos = {mask: i for i, mask in enumerate(basis)}
    columns = []
    for margins in {_margins(mask, t, n) for mask in basis}:
        masks, labels, grid = _closed(*margins)
        for pair, row in zip(labels, grid, strict=True):
            if pair[n] == q:
                vec = np.zeros(len(basis))
                vec[[pos[m] for m in masks]] = row
                columns.append(vec)
    u = np.array(columns)
    size = len(u)
    top = sum(((1 << t)-1) << (i*n+t) for i in range(t))
    z, e = u[:, [pos[m] for m in old]] @ a, u[:, pos[top]]
    assert abs(z @ z - size) < 1e-10
    generators = {}
    for i, j in product(range(n), repeat=2):
        matrix = np.zeros((len(basis),)*2)
        for x in basis:
            for line in range(t):
                src, dst = j+line*n, i+line*n
                if not (x >> src & 1):
                    continue
                y = x ^ (1 << src)
                if y >> dst & 1:
                    continue
                odd = ((x % (1 << src)).bit_count() + (y % (1 << dst)).bit_count()) % 2
                matrix[pos[y | (1 << dst)], pos[x]] += (-1)**odd
        generators[i, j] = u @ matrix @ u.T
    # On the first copy take det^t times the conjugate.
    mixed = sum(np.kron(t*(i == j)*np.eye(size)-v.T, generators[j, i])
                for (i, j), v in generators.items())
    eig, vec = np.linalg.eigh(mixed)
    amplitudes = vec.T @ np.kron(z, e)/np.sqrt(size)
    expected = defaultdict(float)
    for delta in product(range(t+1), repeat=t):
        if tuple(sorted(delta, reverse=True)) != delta:
            continue
        shape = tuple(n-j for j in delta[::-1])+tuple(j for j in delta if j)
        c = sum(j-i for i, width in enumerate(shape) for j in range(width))
        expected[c] += schur(shape, n)/size**2
    for c, probability in expected.items():
        assert abs(sum(amplitudes[np.abs(eig-c) < 1e-8]**2)-probability) < 1e-10


@pytest.mark.parametrize('size', [2, 5, 9])
def test_reversed_inverse_coordinates(size):
    from experiments.color_pair import reversed_inverse

    def decode(angle, phase, torus):
        g = np.eye(size, dtype=complex)
        for i in range(size):
            for j in range(i+1, size):
                c = np.cos(angle[i, j])
                s = np.sin(angle[i, j])*np.exp(1j*phase[i, j])
                g[:, [i, j]] = g[:, [i, j]] @ np.array([[c, -np.conj(s)], [s, c]])
        return g*np.exp(1j*torus)

    rng = np.random.default_rng(18)
    args = rng.normal(size=(size, size)), rng.normal(size=(size, size)), rng.normal(size=size)
    np.testing.assert_allclose(decode(*reversed_inverse(*args)),
                               decode(*args)[::-1, ::-1].conj().T, rtol=0, atol=1e-13)
