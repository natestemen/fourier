"""Full columns and leakage for the virtual H-side cancellation identity."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from open_round import check  # noqa: E402


EXAMPLES = (
    ((1,), (1,), (1,), (1,), ((), (1,))),
    ((1, 1), (1, 1), (2, 1), (2, 1), ((1,), (2, 1))),
    ((2, 1), (1, 2), (2, 1), (2, 1), ((1,), (2,), (2, 1))),
    ((2, 1), (1, 2), (3, 2, 1), (3, 2, 1), ((2, 1), (3, 2, 1))),
    ((1, 2), (1, 1, 2), (1,), (2,), ((), (1,))),
    ((2, 1), (2, 1), (3, 1), (3, 1), ((1,), (2, 1), (3, 1))),
    ((2, 1, 0), (1, 0, 2), (2, 1), (2, 1), ((1,), (1,), (2, 1))),
    ((2, 1), (1, 2), (2, 1), (2, 1), ((1,), (1, 1), (2, 1))),
)


@pytest.mark.parametrize("case", EXAMPLES)
@pytest.mark.parametrize("order", (1, 2))
def test_virtual_exchange_and_all_leakage(case, order):
    result = check(*case, order=order)
    np.testing.assert_allclose(result.target.T @ result.target,
                               np.eye(len(result.target)), atol=2e-14)
    np.testing.assert_allclose(result.target, result.projected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.leakage, 0, atol=2e-14)
    assert result.error < 2e-13


@pytest.mark.parametrize("index", (2, 3, 4, 5))
def test_missing_row_phase_breaks_the_map(index):
    bad = check(*EXAMPLES[index], omit_sign=True)
    assert bad.shared_row_phase
    assert bad.error > 1.5


def test_multiple_hit_counts_and_variable_intermediate_shapes():
    result = check(*EXAMPLES[5])
    assert result.cut_dimension == 75
    assert result.leakage.shape == (62, 22)
    assert len(result.active_degrees) > 3
    assert len(result.middle_totals) > 1


def test_seed_choice_is_restored_coherently():
    # The two possible complete positive paths of lengths 1,1 from (1,) to (2,1).
    a, b = (check(*EXAMPLES[i]) for i in (2, 7))
    np.testing.assert_allclose(a.projected, b.projected, atol=2e-14)
    assert a.error < 2e-13 and b.error < 2e-13


@pytest.mark.parametrize("case", EXAMPLES)
def test_vertical_virtual_chain_positive_pending_row_gauge(case):
    """Exchange two active V paths by signed Young vectors, not a bit relabeling."""
    result = check(*case, dual=True)
    np.testing.assert_allclose(result.target, result.projected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.leakage, 0, atol=2e-14)
    assert result.error < 2e-13


@pytest.mark.parametrize("k", [3, 7, 31, 79, 201])
def test_relative_rounding_and_corners(k):
    from open_round import relative_prefix
    from math import isqrt
    from random import Random

    rng = Random(31337+k)
    for d in (k, 2*k, k*isqrt(k), k*k-1, k*k):
        for heights in (tuple(range(k, 0, -1)), (k*k,), (1,)*(k*k),
                        tuple(sorted((rng.randint(0, k) for _ in range(k)), reverse=True))):
            base, p, l = relative_prefix(heights, k, d)
            assert p**6 * d**5 >= k**10 and (p//2)**6 * d**5 < k**10
            assert (l-1)**4 * k**2 < d**3 <= l**4 * k**2
            assert list(base) == sorted(base, reverse=True)
            assert all(0 <= v-w <= l and (v-w)*p <= v
                       for v, w in zip(heights, base, strict=True))
            assert (sum(heights)-sum(base))*p <= k*k
            assert len({v for v in base if v < p*l}) <= 1+p*(k*k).bit_length()
            if len(base) <= 2*k:
                for j in range(l+1):
                    step = [min(v, w+j) for v, w in zip(heights, base, strict=True)]
                    assert step == sorted(step, reverse=True)
                # Test two-sided changes, including additions along the old zero tail.
                row = list(base) + [0]*k
                for _ in range(min(d, 4*k)):
                    i = rng.randrange(len(row))
                    row[i] = max(0, row[i]+rng.choice([-1, 1]))
                row.sort(reverse=True)
                old = list(base) + [0]*k
                assert sum(abs(a-b) for a, b in zip(old, row, strict=True)) <= d
                for v in set(old):
                    values = [a for a, b in zip(row, old, strict=True) if b == v]
                    assert len(set(values))**2//4 <= sum(abs(a-v) for a in values)


def test_asymmetric_charge_and_uniform_savings():
    from three_halves import root_up
    # K=s^12 and D=K²/s^12 with scaled values to avoid any floating arithmetic.
    for s in (2, 3, 7, 20):
        k = s**12
        d = k*k//s**12
        p, l = s**10, k//s**9
        c = k//s
        assert k*k == c*p*l and d*p == c*c and p <= c
        # A*K^(1/2)*D^(1/4) = DC.
        assert (k*k//p)**4 * k**2 * d == (d*c)**4
        assert k*k*d*l*l <= (d*c)**2
        for small in (1, s**3, s**6, k, k*k):
            for large in (small, k*k):
                n = k*k
                m = min(large, root_up(n*small**2, 3))
                assert small <= m <= large
                assert n**3*m**3 <= n**4*small**2
                if m < large:
                    assert m**3 == n*small**2
