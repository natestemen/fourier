"""Test the hook network against independently transported Young tensors."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import box_channels as bc  # noqa: E402
import box_hook as hook  # noqa: E402
import square_recoupling as sr  # noqa: E402
from pieri_stream import transpose  # noqa: E402


@lru_cache(maxsize=256)
def _twist(t):
    """The tableau-transpose intertwiner with positive row-reading phase."""
    dst = {v: i for i, v in enumerate(sr.words((), transpose(t)))}
    j = np.zeros((len(dst), len(dst)))
    for i, w in enumerate(sr.words((), t)):
        cols = tuple(w[:k+1].count(a) for k, a in enumerate(w))
        inv = sum(a > b for k, a in enumerate(w) for b in w[k+1:])
        j[dst[cols], i] = (-1)**inv
    return j


def _pair_frame(a, b, t, u, v):
    """One column per Young subduction, at fixed input carrier vectors."""
    order = sr._cat((), a, t)
    frame = np.zeros((sr.dim(t), len(sr.subduction(a, b, t))))
    for i, embed in enumerate(sr.subduction(a, b, t)):
        frame[order, i] = np.kron(u, embed @ v)
    return frame


def _first(t):
    return np.eye(sr.dim(t))[:, 0]


@lru_cache(maxsize=128)
def _edge_phase(p, a, b):
    """Transport one binary coupling, without using any crossed entries."""
    rho = p, 1
    u, v = _first(a), _first(b)
    left = _twist(rho) @ _pair_frame(a, b, rho, u, v)
    right = _pair_frame(transpose(a), transpose(b), transpose(rho),
                        _twist(a) @ u, _twist(b) @ v)
    overlap = (right.T @ left).item()
    assert abs(abs(overlap)-1) < 2e-13
    return round(overlap)


def _comb_frame(p, t):
    """Invariant A,B,x,y basis in the full Young carrier for t."""
    columns = []
    for l, m in hook.chains(p, t):
        ab = _pair_frame((p,), (p,), l, np.ones(1), np.ones(1))
        abx = _pair_frame(l, (1,), m, ab[:, 0], np.ones(1))
        columns.append(_pair_frame(m, (1,), t, abx[:, 0], np.ones(1))[:, 0])
    return np.stack(columns, axis=1)


def _copy_change(p, t, conjugate):
    """Overlap with the two direct copies after moving x through B."""
    rho = p, 1
    hook_vector = _first(rho)
    perm = tuple(range(p)) + (2*p,) + tuple(range(p, 2*p)) + (2*p+1,)
    grouped = sr.action((), t, perm).T @ _comb_frame(p, t) @ hook.decoder(p, t)
    if conjugate:
        grouped = _twist(t) @ grouped
        hook_vector = _twist(rho) @ hook_vector
        rho, t = transpose(rho), transpose(t)
    canonical = _pair_frame(rho, rho, t, hook_vector, hook_vector)
    q = canonical.T @ grouped
    np.testing.assert_allclose(q.T @ q, np.eye(len(q)), atol=2e-13)
    np.testing.assert_allclose(canonical @ q, grouped, atol=2e-13)
    return q


@pytest.mark.parametrize("p", [1, 2, 3, 4])
@pytest.mark.parametrize("conjugate", [False, True])
def test_signed_kernel_in_independent_young_gauge(p, conjugate):
    rho = bc.margin(p, 1) if conjugate else (p, 1)
    xs, ys, target = sr.kernel(rho, rho, rho, rho)
    ins, outs, k, leakage = hook.factorization(p, conjugate=conjugate)
    assert leakage < 1e-12
    xindex = {x[:4]: i for i, x in enumerate(xs)}
    yindex = {y: i for i, y in enumerate(ys)}
    assert set(ins) == set(xindex) and set(outs) == set(yindex)
    phases = np.ones(len(xs))
    if conjugate:
        for i, inp in enumerate(ins):
            a, b, c, d = map(transpose, inp)
            phases[i] = (_edge_phase(p, a, b)*_edge_phase(p, a, c)
                         * _edge_phase(p, b, d)*_edge_phase(p, c, d))
    corrected = k*phases
    cols = [xindex[j] for j in ins]
    for t in {y[0] for y in outs}:
        q = _copy_change(p, transpose(t) if conjugate else t, conjugate)
        labels = [(t, i, j) for i, j in product(range(len(q)), repeat=2)]
        actual = np.kron(q, q) @ corrected[[outs.index(y) for y in labels]]
        expected = target[np.ix_([yindex[y] for y in labels], cols)]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def _totals(p):
    """All totals reached by Pieri on the two rows, then two singletons."""
    def extend(a):
        for i in range(len(a)+1):
            if i == len(a):
                yield a+(1,)
            elif i == 0 or a[i-1] > a[i]:
                yield a[:i]+(a[i]+1,)+a[i+1:]
    return {t for j in range(p+1)
            for m in extend((2*p-j, j) if j else (2*p,)) for t in extend(m)}


@pytest.mark.parametrize("p", [1, 2, 3])
def test_projectors_from_actual_singleton_transpositions(p):
    for t in _totals(p):
        c = _comb_frame(p, t)
        for k, projector in enumerate(hook.projectors(p, t)):
            sym = c.copy()
            for i in range(k*p, (k+1)*p):
                perm = list(range(2*p+2))
                perm[i], perm[2*p+k] = perm[2*p+k], perm[i]
                sym += sr.action((), t, tuple(perm)) @ c
            np.testing.assert_allclose(c @ projector, c-sym/(p+1), rtol=0, atol=3e-13)


@pytest.mark.parametrize("p", [4, 16, 64])
def test_all_hook_projectors_including_zero_rank(p):
    ranks = {transpose(t): m for t, m in bc.outputs(p, 1)}
    totals = _totals(p)
    assert set(ranks) < totals
    assert sum(len(hook.chains(p, t))**2 for t in totals) == len(set(hook.tables(p)))
    for t in totals:
        a, b = hook.projectors(p, t)
        d = hook.decoder(p, t)
        assert 0 < len(a) <= 12
        assert d.shape == (len(a), ranks.get(t, 0))
        for op in (a, b):
            np.testing.assert_allclose(op @ op, op, rtol=0, atol=3e-13)
            np.testing.assert_allclose(op, op.T, rtol=0, atol=3e-13)
        np.testing.assert_allclose(a @ b, b @ a, rtol=0, atol=3e-13)
        np.testing.assert_allclose(d.T @ d, np.eye(d.shape[1]), rtol=0, atol=3e-13)
        np.testing.assert_allclose(d @ d.T, a @ b, rtol=0, atol=3e-13)


def test_larger_network_before_copy_erasure():
    p = 8
    ins, outs, u, leakage = hook.factorization(p)
    assert len(ins) == len(outs) == bc.dimension(p, 1)
    assert set(ins) == set(bc.inputs(p, 1))
    assert set(outs) == {(t, i, j) for t, d in bc.outputs(p, 1)
                         for i, j in product(range(d), repeat=2)}
    assert leakage < 1e-12
    np.testing.assert_allclose(u.T @ u, np.eye(len(ins)), rtol=0, atol=1e-12)
    # Dropping the block-interchange sign preserves orthogonality, but
    # introduces an operator-norm error of two on the affected columns.
    signs = np.array([(-1)**(sum(b)*sum(c)) for _, b, c, _ in ins])
    assert set(signs) == {-1, 1}
    assert np.linalg.norm(u-u*signs, ord=2) == pytest.approx(2., abs=1e-12)
