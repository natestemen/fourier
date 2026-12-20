"""Small independent checks for the singular right endpoint and orbit QR."""
from itertools import combinations, permutations, product
from math import comb, factorial, log, prod, sqrt

import numpy as np
import pytest

from test_hecke_carrier import (
    _action, _canonicalize, _column_path, _display_replace, _shape,
)
from test_hecke_crystal import _inverse_scan, _rsk, _transpose, hb, tableaux
from one_sided import seed_column, seeds
from seed_both import reference
from streaming_induction import fourier_basis, partitions, tableau_contents


def _pair_projection(d):
    """A singular complex copy gauge with no vanishing columns."""
    op = np.eye(d, dtype=complex)
    for i in range(0, d-1, 2):
        op[i:i+2, i:i+2] = np.array([[1, 1j], [-1j, 1]]) / 2
    return op


@pytest.mark.parametrize("n", [3, 4])
def test_right_translation_twirl_and_cubic_failure(n):
    perms = list(permutations(range(n)))
    labels = fourier_basis(n)
    f = reference(n)
    m = np.zeros_like(f, dtype=complex)
    p = []
    for j, (shape, left, right) in enumerate(labels):
        basis = tableaux(shape)
        block = _pair_projection(len(basis))
        p.append(np.linalg.norm(block)**2 / len(basis))
        for i, other in enumerate(basis):
            m[labels.index((shape, left, other)), j] = block[i, basis.index(right)]
    # Applied after signed RSK, the adjoint of the proposed endpoint is M†F.
    trial = []
    spectators = {}
    for g in perms:
        inv = np.argsort(g)
        indices = [perms.index(tuple(x[i] for i in inv)) for x in perms]
        trial.append(m.conj().T @ f[:, indices] @ f.T / sqrt(len(perms)))
    op = np.vstack(trial)
    gram = op.conj().T @ op
    np.testing.assert_allclose(gram, np.diag(p), atol=2e-14)
    for i, (shape, left, right) in enumerate(labels):
        indices = [labels.index((shape, left, q)) for q in tableaux(shape)]
        col = op[:, i].reshape(len(perms), -1)
        np.testing.assert_allclose(np.delete(col, indices, axis=1), 0, atol=1e-14)
        kept = col[:, indices]
        np.testing.assert_allclose(kept, spectators.setdefault((shape, right), kept),
                                   atol=1e-14)
    z = np.exp(1j * np.pi / 3)
    update = (2*z-1) * op + (z-1)**2 * op @ gram
    np.testing.assert_allclose(update.conj().T @ update,
                               np.diag(1 - (1 - np.array(p))**3), atol=2e-14)


@pytest.mark.parametrize("width,height,m", [(1, 4, 3), (2, 2, 3), (2, 2, 4)])
def test_singular_recording_and_filtered_replacement(width, height, m):
    n = width * height
    rect = _column_path((width,) * height)
    mixed = False
    for word in permutations(range(m)):
        p, q = _rsk(word)
        if max(p) > height:
            continue
        new_p, saved = _canonicalize(p, width)
        tail = new_p[len(saved):]
        dummy = (1,) * (n-m)
        old = rect + p + dummy
        new = rect + new_p + dummy
        paths = tableaux(_shape(old))
        move = _action(_shape(old), n, n)
        col = move[:, paths.index(old)]
        suffixes = tableaux(_shape(p + dummy))
        idx = suffixes.index(q + dummy)
        d = len(suffixes)
        # A positive compression of a projector need not itself be idempotent.
        gauge = _pair_projection(d) * .75
        vectors = np.zeros((len(paths), d), dtype=complex)
        for j, s in enumerate(suffixes):
            if not gauge[j, idx]:
                continue
            mixed |= (j != idx)
            rec = rect + s
            for i in np.where(np.abs(col) > 1e-10)[0]:
                g = _inverse_scan(paths[i], rec)
                changed, got = _display_replace(g, width, height, m)
                assert got == saved
                gathered = tuple(x - len(saved) for x in changed if len(saved) <= x < m)
                assert _rsk(gathered)[0] == tail
                left, right = _rsk(changed)
                assert right == rec
                vectors[paths.index(left), j] += col[i] * gauge[j, idx]
        output = move.T @ vectors @ gauge.conj()
        expected = np.zeros_like(output)
        expected[paths.index(new)] = (gauge @ gauge)[:, idx]
        np.testing.assert_allclose(output, expected, atol=2e-14)
        assert output[paths.index(new), idx].real >= (.75/2)**2 - 1e-12
        for j, s in enumerate(suffixes):
            candidate = _inverse_scan(new, rect + s)
            suffix = tuple(x-n for x in candidate[n:])
            assert (_rsk(suffix)[1] == q + dummy) == (j == idx)
            if j == idx:
                assert candidate[n+m:] == tuple(range(n+m, 2*n))
                assert suffix[:m] == _inverse_scan(new_p, q)
    assert mixed


def _relabel(seed, target):
    cells = list(zip(target, _transpose(target)))
    return tuple(cells.index(coord) for coord in zip(seed, _transpose(seed)))


def _orbit_column(shape, seed, target):
    basis = tableaux(shape)
    relabel = _relabel(seed, target)
    vec = np.eye(len(basis))[:, basis.index(seed)]
    for i in reversed(hb._reduced(relabel)):
        vec = hb.young(shape, i, 0.) @ vec
    return vec


@pytest.mark.parametrize("n", range(2, 7))
def test_all_seed_pivots_are_positive_and_triangular(n):
    for part in partitions(n):
        shape = tuple(part)
        basis = tableaux(shape)
        for seed in basis:
            contents = tableau_contents(seed)
            inversions = []
            for target in basis:
                relabel = _relabel(seed, target)
                inversions.append([(i, j) for i, j in combinations(range(n), 2)
                                   if relabel[i] > relabel[j]])
            for j, target in enumerate(basis):
                vec = _orbit_column(shape, seed, target)
                pivot = prod(sqrt(1-1/(contents[a]-contents[b])**2)
                             for a, b in inversions[j])
                assert vec[j] == pytest.approx(pivot, abs=1e-14)
                for k in range(len(basis)):
                    if j != k and len(inversions[k]) >= len(inversions[j]):
                        assert abs(vec[k]) < 1e-14


@pytest.mark.parametrize("n", range(2, 6))
def test_direct_signed_double_orbit_factorization(n):
    perms = list(permutations(range(n)))
    labels = fourier_basis(n)
    f = reference(n)
    for part in partitions(n):
        shape = tuple(part)
        basis = tableaux(shape)
        row, col = seeds(shape)
        x, y = [np.column_stack([_orbit_column(shape, seed, q) for q in basis])
                for seed in (row, col)]
        seed = seed_column(shape)
        c = sqrt(factorial(n) / (len(basis) * np.count_nonzero(seed)))
        np.testing.assert_allclose(np.diag(x) * np.diag(y), c, atol=2e-14)
        expected = np.empty((len(perms), len(basis)**2))
        for j, (p, q) in enumerate(product(basis, repeat=2)):
            a, b = _relabel(row, p), np.argsort(_relabel(col, q))
            idx = [perms.index(tuple(a[g[i]] for i in b)) for g in perms]
            expected[idx, j] = seed
        where = [i for i, (s, _, _) in enumerate(labels) if s == shape]
        np.testing.assert_allclose(f[where].T @ np.kron(x, y), expected, atol=2e-14)


@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_column_pair_exchange_bound(p):
    # Work locally, even for squares far too large for dense tests.
    shape = (2,) * p
    _, col = seeds(shape)
    slot = tableaux(shape).index(col)
    total = 1
    for i, j in product(range(1, p), range(p, 2*p-1)):
        first = (set(range(p)) - {i}) | {j}
        q = tuple(1 + sum((x in first) == (k in first) for k in range(x))
                  for x in range(2*p))
        amp = _orbit_column(shape, col, q)[slot]
        assert abs(amp) == pytest.approx(1/p, abs=1e-14)
        total += abs(amp)**2
    assert total == pytest.approx(1 + (p-1)**2/p**2, abs=1e-14)


@pytest.mark.parametrize("p", [2, 3])
def test_prefix_energy_on_column_frame(p):
    shape = (p,) * p
    n = p*p
    k = n//2
    basis = tableaux(shape)
    _, col = seeds(shape)
    energy = np.array([sum(tableau_contents(path)[:k]) for path in basis])
    laws = {}
    for q in basis:
        vec = _orbit_column(shape, col, q)
        counts = tuple(_transpose(q)[:k].count(i) for i in range(1, p+1))
        expected = k*(k-1)/(2*p) - (1 + 1/p) * sum(a*(a-1)/2 for a in counts)
        assert vec @ (energy * vec) == pytest.approx(expected, abs=2e-13)
        variance = (1-1/p**2)*sum(a*(p-a)*b*(p-b)/(p-1)**2
                                  for a, b in combinations(counts, 2))
        assert np.linalg.norm((energy-expected)*vec)**2 == pytest.approx(variance, abs=2e-13)
        if counts not in laws:
            law = {}
            for blocks in product(*(combinations(range(p), a) for a in counts)):
                word = tuple(x for block in blocks for x in reversed(block))
                order = sorted(range(k), key=word.__getitem__)
                perm = tuple(order.index(i) for i in range(k))
                prefix = _shape(_rsk(perm)[0])
                law[prefix] = law.get(prefix, 0) + 1
            laws[counts] = {s: v/sum(law.values()) for s, v in law.items()}
        measured = {}
        for amp, path in zip(vec, basis):
            prefix = _shape(path[:k])
            measured[prefix] = measured.get(prefix, 0) + amp**2
        for prefix in set(measured) | set(laws[counts]):
            assert measured.get(prefix, 0) == pytest.approx(laws[counts].get(prefix, 0), abs=2e-14)


def _dimension(shape):
    hooks = [length - j + sum(w > j for w in shape[i+1:])
             for i, length in enumerate(shape) for j in range(length)]
    return factorial(sum(shape)) // prod(hooks)


@pytest.mark.parametrize("p", [2, 4, 6, 8])
def test_midpoint_weight_and_half_shape_count(p):
    k = p*p//2
    total = _dimension((p,)*p)
    half = _dimension((p,)*(p//2))
    assert half**2 * 2**(k//2) <= (2*k+1)*total
    assert half**2 * comb(2*k, k) * prod(factorial(i+p)*factorial(i+p//2) for i in range(p//2)) == (
        total * prod(factorial(i+3*p//2)*factorial(i) for i in range(p//2)))
    weights = {}
    for slots in combinations(range(2*p), p):
        if sum(slots) != k + p*(p-1)//2:
            continue
        x = tuple(reversed(slots))
        mu = tuple(t - p + i + 1 for i, t in enumerate(x))
        weight = _dimension(mu)*_dimension(tuple(p-a for a in reversed(mu)))
        lhs = weight * prod(factorial(t)*factorial(2*p-1-t) for t in x)
        assert lhs == factorial(k)**2 * prod((a-b)**2 for a, b in combinations(x, 2))
        weights[mu] = weight
    assert sum(weights.values()) == total
    for mu, weight in weights.items():
        other = tuple(sum(w > j for w in mu) for j in range(p))
        assert weights[other] == weight
        twice = [a+b for a, b in zip(mu, other)]
        remaining = sum(v % 2 for v in twice)//2
        rounded = []
        for v in twice:
            up = (v % 2 == 1) and remaining > 0
            rounded.append(v//2 + up)
            remaining -= up
        # Directly check the fractional midpoint, before any rounding loss.
        assert tuple(rounded) in weights

        def logfac(x2):
            lo, hi = x2//2, (x2+1)//2
            return (log(factorial(lo)) + log(factorial(hi)))/2 - (hi-lo)**2/(16*p)

        z2 = [t + 2*(p-i-1) for i, t in enumerate(twice)]
        log_weight = 2*log(factorial(k)) + 2*sum(log((a-b)/2) for a, b in combinations(z2, 2))
        log_weight -= sum(logfac(t) + logfac(4*p-2-t) for t in z2)
        gain = sum((a-b)**2 for a, b in zip(mu, other))/(8*p)
        assert log_weight >= log(weight) + gain - 1e-12
