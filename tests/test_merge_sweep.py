"""Source-batch transfers and coherent extrapolation for signed matching flow."""
from itertools import product
from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from experiments import merge_sweep as ms, merge_collective as mc
from experiments import merge_angular as ma, square_recoupling as sr


def comm(u, v):
    return u @ v-v @ u


@pytest.mark.parametrize("k", [2, 3, 4])
def test_endpoint_grams_and_transfers(k):
    groups = [set(range(0, k, 2)), set(range(1, k, 2))]
    (c, r, s), (f, u, v) = [ms.batch_maps(k, b) for b in groups]
    np.testing.assert_allclose(k*comm(c, f.T), r.T @ u, atol=1e-13)
    np.testing.assert_allclose(comm(c, f), 0, atol=1e-13)
    q = np.array([sum(j in groups[0] for _, j in word) for word in ms.rooks(k)])
    h = np.array([k-len(word) for word in ms.rooks(k)])
    expected = r.T @ r + s.T @ s - np.diag(q+(len(groups[0])-q)*h)
    np.testing.assert_allclose(k*comm(c, c.T), expected, atol=1e-13)
    np.testing.assert_allclose((s+v).T @ (s+v), s.T @ s + v.T @ v, atol=1e-13)
    np.testing.assert_allclose(c+f-c.T-f.T, mc.projected(k)[0], atol=1e-13)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_row_and_column_sums_on_target_width(k):
    groups = [{j} for j in range(k)]
    mats = [ms.batch_maps(k, b)[0] for b in groups]
    grams = [sum(c.T @ c for c in mats), sum(c @ c.T for c in mats)]
    sizes = np.array([len(x) for x in ms.rooks(k)])
    for n in range(k+1):
        mask = sizes == n
        for beta in sr.shapes(k):
            rows = [ma.carrier(k, nu, a, b) for nu in sr.shapes(n)
                    for a, b in ma.margin_pairs(k, nu) if a == beta]
            if not rows:
                continue
            basis = np.column_stack(rows)
            bound = 3*(1+beta[0]**2/k)
            for gram in grams:
                restricted = basis.T @ gram[np.ix_(mask, mask)] @ basis
                assert np.linalg.eigvalsh(restricted)[-1] <= bound+1e-12


@pytest.mark.parametrize("degree", range(2, 7))
def test_connected_batch_count(degree):
    k = 3
    mats = ms.generators(k, [{0}, {1}, {2}])
    for seq in product(range(k), repeat=degree):
        if len(set(seq)) <= degree/2+1:
            continue
        term = mats[seq[-1]]
        for i in reversed(seq[:-1]):
            term = comm(mats[i], term)
        np.testing.assert_allclose(term, 0, atol=1e-13)


@pytest.mark.parametrize("k", [2, 3])
def test_interaction_coefficients_extrapolate_to_zero(k):
    gens = ms.generators(k, [{i} for i in range(k)])
    reps = list(range(1, 8))
    coeff = [ms.series(gens, r, 6) for r in reps]
    for j in range(1, 7):
        weights = ms.weights(reps[:j+1])
        np.testing.assert_allclose(sum(w*coeff[i][j] for i, w in enumerate(weights)),
                                   0, atol=2e-11)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_extrapolated_sweep_vs_exact_physical_rotation(k):
    gens = ms.generators(k, [{i} for i in range(k)])
    t = .3
    exact = expm(t*sum(gens))
    raw = np.linalg.norm(ms.sweep(gens, t, 1)-exact, 2)
    improved = np.linalg.norm(ms.extrapolated(gens, t, [1, 2, 3, 4, 5])-exact, 2)
    assert raw > .01
    assert improved < raw*1e-4


@pytest.mark.parametrize("m", [2, 6, 12, 50, 100])
def test_cubic_weights(m):
    sizes = ms.cubic_sizes(m)
    weights = ms.weights(sizes)
    assert len(set(sizes)) == m
    assert sum(abs(v) for v in weights) < 7
    assert sum(weights) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("h", [0, 1, 2, 3])
def test_plancherel_internal_weight(h):
    k = 3
    n = k-h
    masks = ma.labels(k, n)
    for shape in sr.shapes(n):
        weights = sum(np.sum(ma.carrier(k, shape, a, b)**2, axis=1)
                      for a, b in ma.margin_pairs(k, shape))
        expected = sr.dim(shape)**2/factorial(n)
        np.testing.assert_allclose(weights, np.full(len(masks), expected), atol=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_complete_product_evolution_on_physical_inputs(k):
    from experiments import merge_flow as mf

    batches = [set(range(j, k, 2)) for j in range(2)]
    u = mf.rank_polar(k, 1/np.sqrt(k))
    assert np.linalg.norm(expm(sum(ms.generators(k, batches)))-u, 2) > .2
    assert np.linalg.norm(ms.evolve(k, batches)-u, 2) < 1e-9


@pytest.mark.parametrize("k", [2, 3, 4])
def test_swap_only_physical_derivative_against_incidence(k):
    from experiments import merge_flow as mf

    gens = ms.generators(k, [set(range(j, k, 2)) for j in range(2)])
    generator = ms.physical_connection(k, gens)
    np.testing.assert_allclose(generator(0), sum(gens), atol=1e-12)
    for s in (.3, .8, 1.):
        step = 1e-5
        def exact(t):
            return mf.rank_polar(k, t/np.sqrt(k))
        derivative = (exact(s+step)-exact(s-step))/(2*step)
        np.testing.assert_allclose(exact(s) @ generator(s), derivative, atol=2e-8)
