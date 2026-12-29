"""Integer, analytic and circuit invariants for the fused dyadic walk."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import prod, sqrt
from random import Random

import numpy as np
import pytest

from experiments import qft_walk_tradeoff as walk, uniform_particle as old
from experiments.adjacent_boxes import launch
from experiments.exterior_compiler import _scale
from experiments.fast_log_masses import _log_entry


def test_rounds_gap_bound_and_precision():
    factor = (1+Fraction(3, 1 << 16))*Fraction(9, 8)**2
    assert factor**32 < Fraction(31, 32)**32*2**13
    assert Fraction(22, 28)**4*8 < Fraction(4, 3)**4
    for gap in range(1, 1 << 14):
        h, s = walk.code(gap)
        assert 0 <= s < 64
        assert 1 << (64*h+s) <= gap**64
        assert gap**64*8**64 < 9**64*(1 << (64*h+s))
    for k in range(1, 5000):
        cfg = walk.plan(k, 16)
        t = cfg.rounds
        assert (6*t-3)**2 < 64*k <= (6*t+3)**2
        baseline = old.plan(k, 16)
        assert walk.error_coefficient(k, 16) <= k*(
            (2*baseline.rounds+1)*(12+3*baseline.rank_bits)+3*k.bit_length())


def _log(i, own, other, b, extra=0):
    def total(nodes):
        return sum(_log_entry(abs(i-j), b+16) for j in nodes if j != i)
    return (total(other)-total(own)+extra) >> 16


def _column(cfg, b, x, y, j, extra=0):
    logs = [_log(i, x, y, b, extra) for i in x]
    if j == len(y):
        return walk.proposal(cfg, b, x, logs, None)
    return walk.proposal(cfg, b, x, logs, y[j], _log(y[j], y, x, b, extra))


def test_small_star_amplification():
    cfg = walk.plan(5, 3)
    b = 16
    for size in range(1, 9, 2):
        for nodes in combinations(range(8), size):
            x, y = nodes[::2], nodes[1::2]
            k = len(x)
            B = np.zeros((k, k))
            for j in range(k):
                for i, row in enumerate(_column(cfg, b, x, y, j)):
                    weight = row.width/(cfg.capacity << cfg.proposal_bits)
                    assert (row.signed_gap < 0) == (j < len(y) and i <= j)
                    B[i, j] = (np.sign(row.signed_gap)*sqrt(weight)
                               * float(walk.correction(cfg, b, row)))
            A = launch(x, y).target
            assert np.linalg.norm(B-cfg.scale*A, 2) <= 2*2.**-b
            I = np.eye(k)
            L = np.vstack((I, np.zeros_like(I)))
            R = np.vstack((B, np.linalg.cholesky(I-B.T @ B).T))
            state = R.copy()
            for _ in range(cfg.rounds):
                state -= 2*L @ (L.T @ state)
                state = 2*R @ (R.T @ state)-state
            assert np.linalg.norm(state-L @ A, 2) <= 8*(2*cfg.rounds+1)*2.**-b


def test_cdf_overflow_and_dirty_rank_inverse():
    # Model Boolean actions on both sides of the threshold uncomputation.
    cfg = walk.plan(5, 4)
    D = 1 << cfg.proposal_bits
    x, y = (0, 4, 8, 15), (1, 6, 9)
    for j in range(len(x)):
        rows = _column(cfg, 16, x, y, j)
        ends = [sum(r.width for r in rows[:i+1]) for i in range(len(x))]
        starts = [0]+ends[:-1]+[0]*((1 << cfg.rank_bits)-len(x))

        def write(rank, miss, z):
            flags = [False]+[z < end for end in ends]
            for i in range(len(rows)):
                if flags[i+1] ^ flags[i]:
                    rank ^= i
            return rank, miss ^ (not flags[-1])

        for rank, miss, z in product(range(1 << cfg.rank_bits), (0, 1), range(D)):
            out, flag = write(rank, miss, z)
            offset = 0 if flag else starts[out]
            low = (z-offset) % D
            assert write(out, flag, (low+offset) % D) == (rank, miss)
            if not rank and not miss:
                label, residual = old.decode(rows, z)
                assert (None if flag else out, low) == (label, residual)
                if flag:
                    assert out == 0 and low == z
                else:
                    assert low < rows[out].width


@pytest.mark.parametrize("b", [16, 49, 80])
def test_sparse_interlacing_vs_exact_products(b):
    def mass(i, own, other):
        return Fraction(prod(abs(i-j) for j in other),
                        prod(abs(i-j) for j in own if j != i))

    rng = Random(b)
    xys = sorted(rng.sample(range(1 << 23), 19))
    x, y = xys[::2], xys[1::2]
    cfg = walk.plan(17, 23)
    scale2 = Fraction(_scale(1, cfg.rounds, b+32), 1 << (b+32))
    for extra in (0, 65535):
        for j in range(len(x)):
            beta = 1 if j == len(y) else mass(y[j], y, x)
            rows = _column(cfg, b, x, y, j, extra)
            assert sum(row.width for row in rows) < (1 << cfg.proposal_bits)
            for i, row in enumerate(rows):
                target = scale2*mass(x[i], x, y)*beta/row.signed_gap**2
                probability = walk.correction(cfg, b, row)
                got = probability**2*row.width/(cfg.capacity << cfg.proposal_bits)
                assert 0 <= probability <= 1
                # The difference of squared amplitudes divided by the ideal
                # amplitude majorizes the unsigned amplitude error.
                assert (got-target)**2 * (1 << (2*b)) <= 4*target


def test_fusion_on_dirty_superpositions_and_control():
    # Toy launches, with arbitrary amplitudes on xy, the signal z and
    # an immutable control c. Scratch a=x xor c, b=y xor c starts clean.
    rng = np.random.default_rng(105)
    init = np.zeros((2,)*6, complex)
    init[..., 0, 0] = rng.normal(size=(2,)*4)+1j*rng.normal(size=(2,)*4)
    init /= np.linalg.norm(init)

    def simulate(events):
        state = init
        for event in events:
            out = np.zeros_like(state)
            for x, y, z, c, a, b in product(range(2), repeat=6):
                amp = state[x, y, z, c, a, b]
                if event.endswith("_x"):
                    a ^= x ^ c
                elif event.endswith("_y"):
                    b ^= y ^ c
                elif event in ("rank", "inverse_rank"):
                    x ^= b & z
                elif event in ("correct", "inverse_correct"):
                    z ^= a & b
                elif event in ("L", "inverse_L"):
                    # A Hadamard on y really changes its superposition.
                    out[x, 0, z, c, a, b] += amp/sqrt(2)
                    out[x, 1, z, c, a, b] += (-1)**y*amp/sqrt(2)
                    continue
                elif event == "phase_L":
                    amp *= -1 if y == z == 0 else 1
                else:
                    assert event == "phase_R"
                    amp *= 1 if x == z == 0 else -1
                out[x, y, z, c, a, b] += amp
            state = out
        assert np.linalg.norm(state[..., 0, 0]) == pytest.approx(1)
        return state

    for t in (1, 2, 7):
        fused = list(walk.schedule(t))
        plain = list(walk.schedule(t, fused=False))
        for axis in ("x", "y"):
            for op in ("open_", "close_"):
                assert Counter(fused)[op+axis] == t+1
                assert Counter(plain)[op+axis] == 2*t+1
        assert np.allclose(simulate(fused), simulate(plain))


def test_four_t_and_and_both_measurement_branches():
    h = np.array([[1, 1], [1, -1]])/sqrt(2)
    t = np.diag([1, np.exp(1j*np.pi/4)])
    x = np.array([[0, 1], [1, 0]])
    for a, b in product(range(2), repeat=2):
        cx_a, cx_b = (x if bit else np.eye(2) for bit in (a, b))
        st = np.array([1, 0])
        for gate in (h, t, cx_b, t.conj(), cx_a, t, cx_b, t.conj(), h, t.conj()**2):
            st = gate @ st
        assert np.allclose(st, np.eye(2)[a & b])
        for m in (0, 1):
            assert (-1)**(a*b*m)*(h @ st)[m] == pytest.approx(1/sqrt(2))


def test_controlled_h_has_no_relative_phase():
    h = np.array([[1, 1], [1, -1]])/sqrt(2)
    s = np.diag([1, 1j])
    t = np.diag([1, np.exp(1j*np.pi/4)])
    u = s @ h @ t @ h @ s.conj().T
    pair = np.kron(np.eye(2), u)
    cz = np.diag([1, 1, 1, -1])
    assert np.allclose(pair @ cz @ pair.conj().T, np.block([
        [np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), h]]))


def test_carry_ladder_and_public_angle_count():
    for w in range(1, 6):
        for a, b, c in product(range(1 << w), range(1 << w), (0, 1)):
            carry = [c]

            def next_bit(i):
                ai, bi, ci = a >> i & 1, b >> i & 1, carry[i]
                return ci ^ ((ai ^ ci) & (bi ^ ci))

            for i in range(w-1):
                carry.append(next_bit(i))
            expected = (a+b+c) % (1 << w)
            for i in reversed(range(w)):
                b ^= ((a >> i & 1) ^ carry[i]) << i
                if i:
                    assert carry.pop() == next_bit(i-1)
            assert b == expected and carry == [c]
    for k in range(1, 500):
        levels = range((k-1).bit_length())
        splits = [i for i in levels if 0 < (k-1) % (1 << (i+1))+1-(1 << i) < 1 << i]
        assert len(splits) == k.bit_count()-1


def test_prices_and_archived_walk_totals():
    for k, d, p, b in ((1, 1, 1, 16), (141, 15, 17, 49), (1414, 21, 40, 62)):
        measured = walk.cost(k, d, p, b)
        coherent = walk.cost(k, d, p, b, measured=False)
        ands = (measured.columns+measured.rows+measured.launches
                + measured.reflections+measured.adders)
        assert measured.toffoli == ands+measured.exact_ccx
        assert measured.t_count == 4*ands+7*measured.exact_ccx+2*measured.controlled_h
        assert coherent.toffoli == measured.toffoli+ands
        assert coherent.t_count == measured.t_count+4*ands
        assert coherent.two_qubit == measured.two_qubit+2*ands
        assert measured.toffoli == p*walk.cost(k, d, 1, b).toffoli
        assert measured.qubits >= p*measured.coins
        assert measured.toffoli < walk.cost(k, d, p, b, fused=False).toffoli

    rows = list(walk.benchmark())
    assert [r["n"] for r in rows] == [100, 1000, 10000, 100000, 1000000]
    assert rows[2]["toffoli"] == 8_401_241_115_960
    for row in rows:
        assert 3*row["toffoli"] < row["old"]
        assert row["toffoli"] < row["unfused"] < row["coherent"] < row["old"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        walk.cost(4, 6, 5, 16)
    with pytest.raises(ValueError):
        walk.cost(4, 6, 3, 15)
    with pytest.raises(ValueError):
        walk.proposal(walk.plan(4, 6), 16, (4,), (0,), None, 1)
