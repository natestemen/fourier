"""Checks of the coherent ordered product, inverse and interval probe."""

import numpy as np
import pytest

from experiments import ferrers_batch as fb


@pytest.mark.parametrize("seed", [0, 4, 10, 21])
def test_ordered_product(seed):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, 11)
    edges = np.cumsum([0, *sizes])
    tag = np.repeat(np.arange(len(sizes)), sizes)
    x = rng.normal(size=(len(tag), len(tag), 2))
    q = (x[:, :, 0]+1j*x[:, :, 1])*(tag[:, None] > tag[None, :])
    q *= [0.002, 0.11, 0.7, 3.][seed % 4]
    u, m = fb.assembly(q, edges)
    np.testing.assert_allclose(u, fb.direct(q, edges), atol=2.e-11)
    np.testing.assert_allclose(u.conj().T@u, np.eye(len(u)), atol=2.e-11)
    total = sum(np.linalg.norm(q[a:b], 2)**2 for a, b in zip(edges, edges[1:]))
    bound = 1+2*np.sqrt(total)*(np.sqrt(total)+np.sqrt(1+total))
    assert np.linalg.norm(np.linalg.inv(m), 2) <= bound + 1.e-12


@pytest.mark.parametrize("width", [1, 2, 37, 10**6])
def test_truncated_half_angle(width):
    for b in (width, 4*width):
        values = np.linspace(.5*width, width, 51)
        expected = 1/(np.sqrt(1+values)+np.sqrt(values))
        actual = np.sqrt(values)*fb.half_angle(values, b, 256)
        np.testing.assert_allclose(actual, expected, rtol=2.e-13)
        off = fb.half_angle(np.linspace(0, b, 101), b, 13)
        assert np.all((0 < off) & (off <= 13**2/(2*b)))


@pytest.mark.parametrize("hist,dual", [
    ((2, 1), True), ((3,), True), ((1, 1, 1), True),
    ((2, 2, 1), False), ((3, 1, 1), False), ((3, 2, 1), False),
    ((1, 1, 1, 1), False),
])
def test_recover_start_in_superposition(hist, dual):
    keys, edges, raw, starts = fb.data(hist, dual)
    full, _ = fb.assembly(fb.partial(raw, edges, 0, 0), edges)
    states = {r: full[:, edges[r]:edges[r+1]]@hw for r, hw in starts.items()}
    # Every initial interval of indices and every buffer covering that interval.
    for k in range(len(keys)):
        for a in range(k+1):
            active = [r for r in starts if a <= r <= k]
            if not active:
                continue
            suffix, _ = fb.assembly(fb.partial(raw, edges, a, k), edges)
            mid = np.hstack([suffix.T@states[r] for r in active])
            truth = np.hstack([(keys[r]-keys[k])*(suffix.T@states[r]) for r in active])
            np.testing.assert_allclose(mid[edges[k+1]:], 0., atol=2.e-12)
            np.testing.assert_allclose(fb.probe(raw, edges, a, k, mid), truth, atol=2.e-12)
            np.testing.assert_allclose(mid.T@mid, np.eye(mid.shape[1]), atol=2.e-12)


@pytest.mark.parametrize("hist,dual", [
    ((2, 1), True), ((3,), True), ((3, 1, 1), False), ((3, 2, 1), False),
])
def test_polynomial_batches_across_refinements(hist, dual):
    keys, edges, raw, starts = fb.data(hist, dual)
    exact = fb.direct(fb.partial(raw, edges, 0, 0), edges)
    for r, highest in starts.items():
        ref = exact[:, edges[r]:edges[r+1]]@highest
        batch = fb.partial(raw, edges, r, r, keys=keys, terms=384)
        full, _ = fb.assembly(batch, edges)
        state = full[:, edges[r]:edges[r+1]]@highest
        np.testing.assert_allclose(state, ref, atol=5.e-12)
        width = 1 << int(keys[0]-keys[-1]).bit_length()
        lo = keys[-1]
        while True:
            a = np.flatnonzero(keys <= lo+width)[0]
            k = np.flatnonzero(keys >= lo-width)[-1]
            q = fb.partial(raw, edges, a, k, keys=keys, terms=384)
            undo = fb.assembly(q, edges)[0].T
            mid = undo@state
            y = fb.probe(raw, edges, a, k, mid)
            estimate = (mid[:, 0] @ y[:, 0])+keys[k]
            np.testing.assert_allclose(y, (estimate-keys[k])*mid, atol=1.e-11)
            assert abs(estimate-keys[r]) < 1.e-11
            if width <= 2:
                assert round(estimate) == keys[r]
                break
            # Deliberately bias the admissible coarse estimate.
            width //= 2
            lo = round(estimate+(-1)**r*width/8)-width//2
            assert lo <= keys[r] <= lo+width
