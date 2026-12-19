"""Independent checks of dyadic proposals, coin thresholds and polar errors."""
from fractions import Fraction
from itertools import combinations
from math import prod
from random import Random

import numpy as np
import pytest

from experiments import uniform_particle as up
from experiments.adjacent_boxes import launch
from experiments.exterior_compiler import _scale
from experiments.fast_log_masses import _log_entry
from experiments.gap_logs import logs


def _signed_log(site, own, other, b):
    f = b+16
    result = (sum(_log_entry(abs(site-y), f) for y in other)
              - sum(_log_entry(abs(site-y), f) for y in own if y != site))
    return (result+(1 << 15)) >> 16


def _layout(x, y, k, b):
    a = tuple(_signed_log(site, x, y, b) for site in x)
    c = tuple(_signed_log(site, y, x, b) for site in y)
    off = (k-len(x))*(123,)
    return x+off, y+off, a+off+c+off


def test_proposal_bound_rounding_and_integer_gap_codes():
    # Bounds valid at all b>=16, raised to avoid any floating arithmetic.
    eta = (1+Fraction(3, 1 << 16))*Fraction(33, 32)**2
    assert eta**32 < Fraction(31, 32)**32 * 2**5
    assert Fraction(22, 28)**8 * 2**5 < Fraction(17, 14)**8
    for gap in range(1, 1 << 14):
        h, s = up._code(gap)
        assert 0 <= s < 64
        assert 1 << (64*h+s) <= gap**64
        assert gap**64 * 32**64 < 33**64 * (1 << (64*h+s+1))


def test_coin_inversion_and_conditional_hadamard_erasure():
    k, b = 7, 20
    cfg = up.plan(k, 6)
    x, y = (0, 4, 6, 12, 20, 63), (1, 5, 8, 17, 24)
    xl = tuple(_signed_log(i, x, y, b) for i in x)
    for source in y+(None,):
        yl = 0 if source is None else _signed_log(source, y, x, b)
        rows = up.proposal(cfg, b, x, xl, source, yl)
        D = 1 << cfg.proposal_bits
        decoded = [up.decode(rows, z) for z in range(D)]
        assert len(set(decoded)) == D
        assert sum(r.width for r in rows) < D
        for i, row in enumerate(rows):
            offsets = [s for rank, s in decoded if rank == i]
            assert offsets == list(range(row.width))
            # Walsh characters sum to zero on every nonzero frequency.
            for frequency in range(row.width):
                assert sum((-1)**((z & frequency).bit_count()) for z in offsets) == (
                    row.width if frequency == 0 else 0)
        for z in range(sum(r.width for r in rows), D):
            assert decoded[z] == (None, z)


def test_small_square_and_star_overlaps_and_amplification():
    # Work in an orthogonal basis for signal labels to avoid enumerating
    # the enormous space of all independent comparison coins.
    b, k = 16, 5
    cfg = up.plan(k, 3)
    count = 0
    for length in range(1, 9):
        for nodes in combinations(range(8), length):
            x, y = nodes[1-length % 2::2], nodes[length % 2::2]
            active = len(x)
            a = launch(x, y).target
            B = np.array(up.overlap(cfg, b, *_layout(x, y, k, b), active))
            assert np.linalg.norm(B-cfg.scale*a, 2) <= 3*2.**-b
            I = np.eye(active)
            L = np.vstack((I, np.zeros_like(I)))
            R = np.vstack((B, np.linalg.cholesky(I-B.T @ B).T))
            assert np.allclose(R.T @ R, I)
            state = R.copy()
            for _ in range(cfg.rounds):
                state -= 2*L @ (L.T @ state)
                state = 2*R @ (R.T @ state)-state
            assert np.linalg.norm(state-L @ a, 2) <= 12*(2*cfg.rounds+1)*2.**-b
            count += 1
    assert count == 255


def test_full_staircase_with_gap_table_and_exact_spot_checks():
    n, k, d, b = 10_000, 141, 15, 60
    x = tuple(range(n-140, n+141, 2))
    y = tuple(range(n-139, n+140, 2))
    table = logs(n, k, d, b, x, y, k)
    cfg = up.plan(k, d)
    B = np.array(up.overlap(cfg, b, x, y, table, k))
    assert np.linalg.norm(B @ B.T-np.eye(k)*cfg.scale**2) < 1e-14
    # Also check selected labels against exact rational gap products.
    _exact_checks(cfg, b, x, y, table, (0, 1, 42, 97, 139, 140))


def _exact_checks(cfg, b, x, y, table, sources):
    def mass(i, own, other):
        return Fraction(prod(abs(i-j) for j in other),
                        prod(abs(i-j) for j in own if j != i))

    m = len(x)
    sq = Fraction(_scale(1, cfg.rounds, b+20), 1 << (b+20))
    for j in sources:
        src = None if j == len(y) else y[j]
        yl = 0 if src is None else table[cfg.capacity+j]
        beta = 1 if src is None else mass(src, y, x)
        rows = up.proposal(cfg, b, x, table[:m], src, yl)
        for i in {0, m//2, m-1}:
            row = rows[i]
            exact = sq*mass(x[i], x, y)*beta/row.signed_gap**2
            got = up.correction(cfg, b, row)**2*row.width/(cfg.capacity << cfg.proposal_bits)
            # |sqrt(got)-sqrt(exact)| <= |got-exact|/sqrt(exact).
            assert (got-exact)**2 * (1 << (2*b)) <= 9*exact


@pytest.mark.parametrize("b", [16, 30, 80])
def test_sparse_coordinate_pairs_with_up_and_down_log_rounding(b):
    rng = Random(b)
    for count in (7, 8, 13, 14):
        coords = tuple(sorted(rng.sample(range(1 << 23), count)))
        x, y = coords[1-count % 2::2], coords[count % 2::2]
        cfg = up.plan(len(x), 23)
        for up_round in (False, True):
            # For tiny log errors the grid is still required to be a probability.
            def approx(i, a, c):
                val = _signed_log(i, a, c, b+16)
                return (val + (2**16-1 if up_round else 0)) >> 16
            table = tuple(approx(i, x, y) for i in x)+tuple(approx(i, y, x) for i in y)
            _exact_checks(cfg, b, x, y, table, range(len(x)))


def test_schedule_and_all_prices():
    k, d = 141, 15
    cfg = up.plan(k, d)
    err = Fraction(1, 8*298_242*10**6)
    prec = up.precision(k, d, err)
    assert prec.arithmetic + prec.slots*prec.synthesis_per_slot <= err
    assert (prec.angle_bits, cfg.rounds) == (60, 14)
    assert cfg.per_particle == 0 and cfg.public_per_particle == 232
    std = up.cost(k, d, 1, 60)
    rel = up.cost(k, d, 1, 60, relative=True)
    assert std.total == 86_119_656 and rel.total == 59_985_552
    assert rel.rotations == std.rotations and rel.reflections == std.reflections
    assert up.cost(k, d, 8, 60).total == 8*std.total
    for cap in range(1, 5000):
        t = up.plan(cap, d).rounds
        assert (14*t-7)**2 < 17**2*cap <= (14*t+7)**2


def test_invalid_layout():
    with pytest.raises(ValueError):
        up.plan(0, 1)
    with pytest.raises(ValueError):
        up.precision(7, 4, 0)
    with pytest.raises(ValueError):
        up.cost(2, 2, 3, 60)
    with pytest.raises(ValueError):
        up.cost(7, 4, 1, 5)
    with pytest.raises(ValueError):
        up.proposal(up.plan(2, 3), 20, (3, 5), (0, 0), 3)
