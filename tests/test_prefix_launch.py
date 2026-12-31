"""Check finite coins, dirty CDF transport and the amplified two-sided walk."""
from itertools import combinations, product
from math import sqrt
from random import Random

import numpy as np
import pytest
from scipy.linalg import hadamard

from experiments.prefix_launch import (
    Prefix, Window, _threshold_bits, clean_amplitude, emit_uniform, launch, uniform_threshold,
)
from experiments.reversible_gate_ir import BooleanBuilder, Circuit


def _sampler(m, p, capacity):
    """Small statevector on r, comparison coin and flag, without projection."""
    size, threshold = uniform_threshold(m, p)
    count = 1 << p
    # Prepare uniform proposal and comparison coin, XOR the predicate into
    # the flag, then un-H the comparison coin.
    v = np.zeros((capacity, count, 2))
    v[:size, :threshold, 1] = v[:size, threshold:, 0] = 1 / sqrt(size * count)
    v = (hadamard(count) / sqrt(count)) @ v
    marked = v.copy()
    marked[:m, 0, 1] *= -1
    state = 2 * np.vdot(v, marked) * v - marked
    return state[:, :, ::-1]  # reset the good flag


@pytest.mark.parametrize("w,p", [(1, 1), (2, 3), (3, 2), (3, 4)])
def test_uniform_emitted_gates_on_all_masses_in_superposition(w, p):
    circuit = Circuit()
    mass, proposal, coin = circuit.allocate(w), circuit.allocate(w), circuit.allocate(p)
    flag, = circuit.allocate(1)
    emit_uniform(circuit, mass, proposal, coin, flag)
    assert circuit.gate_counts.keys() <= {"ccx", "cx", "x", "h", "t", "tdg", "s", "sdg", "z"}
    source = {m: complex(1, m) / (1 << w) for m in range(1 << w)}
    result = circuit.simulate(source, cutoff=1e-12)
    expected = {}
    for m, amp in source.items():
        state = _sampler(max(1, m), p, 1 << w)
        for r, j, bit in np.argwhere(abs(state) > 1e-12):
            idx = m + int((r + ((j + (bit << p)) << w)) << w)
            expected[idx] = amp * state[r, j, bit]
    # No ignored bits, so a single residual arithmetic wire would fail.
    assert result == pytest.approx(expected, abs=1e-12, rel=0)
    assert circuit.inverse().simulate(result, cutoff=1e-12) == pytest.approx(
        source, abs=1e-12, rel=0
    )


@pytest.mark.parametrize("w,p", [(8, 5), (4, 18), (41, 8)])
def test_nonrestoring_threshold_is_exact(w, p):
    c = Circuit()
    mass, output = c.allocate(w), c.allocate(w+p)
    b = BooleanBuilder(c)
    mask, threshold = _threshold_bits(b, mass, p)
    b.copy_then_uncompute(tuple(mask) + threshold, output)
    cases = range(1, 1 << w) if w <= 8 else (1, 3, (1 << (w-1))+1, (1 << w)-1)
    for m in cases:
        size, cutoff = uniform_threshold(m, p)
        assert c.simulate_basis(m) == (m | ((size-1) << w) | (cutoff << (2*w)), 1)


@pytest.mark.parametrize("p", [2, 3, 5, 7])
def test_comparison_coin_and_one_exact_reflection_pair(p):
    for m in range(1, 20):
        state = _sampler(m, p, 32)
        target = np.zeros_like(state)
        target[:m, 0, 0] = 1 / sqrt(m)
        assert abs(np.linalg.norm(state) - 1) < 2e-13
        assert np.linalg.norm(state - target) <= sqrt(12) * 2**-p
        assert abs(np.vdot(state, target) - clean_amplitude(m, p)) < 2e-13


@pytest.mark.parametrize("masses,first,last", [((4, 3, 1, 6, 3), 1, 4), ((5, 1), 0, 2)])
def test_inverse_sampler_clears_each_conditional_remainder(masses, first, last):
    table = Prefix(range(len(masses)), masses)
    w, = table.windows([(first, last)])
    p, capacity = 5, 1 << sum(masses).bit_length()
    state = _sampler(w.mass, p, capacity)
    coins, labels, overflow = table.transport([w] * capacity, range(capacity), [0] * capacity)
    # Separate signal coins on the forward and backward samplers. The clean
    # bra of the adjoint on each rank is its sampler ket transposed.
    clean = np.zeros(len(table.masses))
    unflagged = np.zeros_like(clean)
    for i, m in enumerate(table.masses):
        bra = _sampler(m, p, capacity)
        clean[i] = sum(state[r, 0, 0] * bra[c, 0, 0]
                       for r, c in enumerate(coins) if labels[r] == i and not overflow[r])
        unflagged[i] = sum(state[r, 0, 0] * bra[c, 0, 0]
                           for r, c in enumerate(coins) if labels[r] == i)
    if masses == (5, 1):
        # r=6,7 can have clean comparison coins in *both* samplers.
        assert unflagged[0] > clean[0] + 1e-7
    np.testing.assert_allclose(clean, [table.clean(w, i, p) for i in range(len(masses))],
                               atol=3e-15, rtol=0)
    target = np.zeros_like(clean)
    target[first:last] = np.sqrt(np.array(masses[first:last]) / w.mass)
    assert sqrt(2 - 2 * (clean @ target)) <= 2 * sqrt(12) * 2**-p


def test_batched_transport_repeated_windows_missing_labels_and_overflow():
    table = Prefix((3, 4, 9, 20), (3, 7, 2, 1))
    windows = table.windows([(3, 10), (-2, 2), (4, 10), (4, 10), (8, 45)])
    assert windows == [Window(0, 12), Window(0, 0), Window(3, 12),
                       Window(3, 12), Window(10, 13)]
    batch = list(product(windows, range(16), range(8), range(2)))
    ws, coins, labels, flags = map(list, zip(*batch))
    new, keys, overflow = table.transport(ws, coins, labels, flags)
    assert table.transport(ws, new, keys, overflow, inverse=True) == (coins, labels, flags)
    for (w, r, q, b), c, i, flag in zip(batch, new, keys, overflow):
        assert flag == b ^ int(r >= w.mass)
        if r >= w.mass:
            assert i == q
        elif q == 0:
            assert table.sums[i] + c == w.start + r
            assert 0 <= c < table.masses[i]
    empty = Prefix((), ())
    assert empty.windows([(0, 80)]) == [Window(0, 0)]


def test_large_integer_prefix_and_threshold_do_not_use_binary64():
    rng = Random(7912)
    masses = [rng.getrandbits(320) + 1 for _ in range(115)]
    table = Prefix(range(len(masses)), masses)
    w, = table.windows([(11, 100)])
    assert w.mass == sum(masses[11:100])
    r = [0, w.mass - 1, w.mass, table.sums[-1] - 1]
    coins, labels, overflow = table.transport([w] * 4, r, [0] * 4)
    assert labels == [11, 99, 0, 0]
    assert overflow == [0, 0, 1, 1]
    assert coins[:2] == [0, masses[99] - 1]
    d, u = uniform_threshold(w.mass, 197)
    assert 4 * w.mass * u**2 <= d << 394 < 4 * w.mass * (u + 1)**2


def _check(x, y, d, p, **kwargs):
    cfg = launch(x, y, bits=d, precision=p, **kwargs)
    assert 4 * d + 3 <= cfg.descriptors < 2 * (4 * d + 3)
    for m in (cfg.left, cfg.right, cfg.target):
        np.testing.assert_allclose(m.T @ m, np.eye(len(x)), atol=2e-14, rtol=0)
    overlap = cfg.left.T @ cfg.right
    assert np.linalg.norm(overlap - cfg.scale * cfg.target, 2) <= 36 * 2**-p + 1e-14
    # Include the private failure subspaces when checking amplification.
    error = np.linalg.norm(cfg.walk() - cfg.left @ cfg.target, 2)
    assert error <= cfg.error_bound + 1e-12
    return error


def test_all_three_bit_interlacings():
    for n in range(1, 9):
        for points in combinations(range(8), n):
            x, y = points[::2], points[1::2]
            if n % 2 == 0:
                x, y = y, x
            _check(x, y, 3, 31)


@pytest.mark.parametrize("x,y", [
    ((1, 4, 7), (0, 3, 6)),
    ((0, 5, 13), (1, 11)),
])
def test_compressed_multipoles_through_amplification(x, y):
    assert _check(x, y, 4, 32, compressed=True) < 1e-7


@pytest.mark.parametrize("x,y", [
    ((0,), ()),
    ((1,), (0,)),
    ((0, 1 << 12, 65535), (2, 65534)),
    ((2, 5, 65535), (0, 4, 65534)),
])
def test_precision_sweep(x, y):
    coarse = _check(x, y, 16, 9)
    fine = _check(x, y, 16, 36)
    assert fine < coarse
    assert fine < 1e-8


@pytest.mark.parametrize("x,y", [((), ()), ((0,), (1,)), ((1, 1), (0,)),
                                 ((0, 2), (2,)), ((2, 4), ()), ((-1,), ())])
def test_invalid_input(x, y):
    with pytest.raises(ValueError):
        launch(x, y, bits=3, precision=23)
