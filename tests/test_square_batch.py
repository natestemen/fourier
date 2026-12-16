"""Signs, sector leakage, sparse grouping and commutator correction checks."""

from math import exp, log, sqrt
from pathlib import Path
from random import Random
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from square_batch import (  # noqa: E402
    collective, commutator_defect, direct, generator, group_errors,
)


@pytest.mark.parametrize("x", [(), (5,), (-3, -1), (-3, 0, 3), (-8, -3, -1, 11),
                               tuple(range(-5, 6, 2)), (-15, -12, -3, 0, 4)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_antichain_spin_exchange(x, sign):
    for k in range(len(x)+1):
        a, leakage = collective(x, k, sign)
        b, reference_leakage = direct(x, k, sign)
        np.testing.assert_allclose(a, b, atol=1e-13)
        np.testing.assert_allclose(leakage, 0, atol=1e-13)
        np.testing.assert_allclose(reference_leakage, 0, atol=1e-13)


@pytest.mark.parametrize("n", [8, 17, 39, 92])
def test_group_cost(n):
    random = Random(n)
    for x in (tuple(range(0, 2*n, 2)), tuple(2*i+u for i, u in enumerate(
            sorted(random.sample(range(7*n), n))))):
        m = int(np.ceil(n**(1/3)))
        for r in range(m):
            for state in (0, (1 << n)-1, (1 << (n//2))-1, random.getrandbits(n)):
                p, q, frozen, deviation = group_errors(x, m, r, state)
                assert max(a/b for a, b in zip(p, q)) <= exp(2)*sqrt(m)
                assert max(q) <= (1+n/m)*(5+2*log(n))
                assert frozen <= sqrt(p[0]*p[1])*(1+1e-12)
                assert deviation <= frozen*(exp((1+log(n))/m)-1)


@pytest.mark.parametrize("t", [.01, .1, .3])
def test_defect_integral(t):
    x = (-3, 0, 2, 4)
    a, b = generator(x, (0, 2)), generator(x, (1, 3))
    np.testing.assert_allclose(a+b, generator(x))
    true, correction = commutator_defect([a/2, b, a/2], t, 2)
    np.testing.assert_allclose(true, correction, atol=1e-13)
    assert np.linalg.norm(true) > 1e-7


@pytest.mark.parametrize("base,end", [
    ((), (4, 2)), ((3, 1), (5, 3, 2)), ((2, 1), (4, 3, 1)),
    ((3, 1, 1), (6, 3, 2)), ((3, 2, 1), (5, 4, 2, 1)),
    ((), (2, 2)), ((), (5,)), ((4, 2), (6, 4, 2)),
])
@pytest.mark.parametrize("sign", [-1, 1])
def test_skew_with_forced_pairs_and_row_chains(base, end, sign):
    from square_batch import skew_check
    if sign == -1:
        def transpose(shape):
            return tuple(sum(u >= j for u in shape)
                         for j in range(1, max(shape, default=0)+1))
        base, end = transpose(base), transpose(end)
    count = 0
    for k in range(sum(end) - sum(base) + 1):
        try:
            reference, actual, leakage, extra = skew_check(base, end, k, sign)
        except ValueError as exc:
            if str(exc) != "empty sector":
                raise
            continue
        count += 1
        np.testing.assert_allclose(reference, actual, atol=1e-13)
        np.testing.assert_allclose(leakage, 0, atol=1e-13)
        np.testing.assert_allclose(extra, 0, atol=1e-13)
    assert count > 0


@pytest.mark.parametrize("x", [(-5, -4, -3, -1, 0, 1), (-5, -4, -2, -1, 1, 2),
                                (-5, -3, -1, 1, 3, 5)])
def test_legal_commutator_and_absolute_row_sums(x):
    n = len(x)
    h = generator(x)
    for state in range(len(h)):
        a = state.bit_count()
        q = n-a
        upper = sqrt(q*(q+a*(1+log(n)))) + sqrt(a*(a+q*(1+log(n))))
        assert sum(abs(h[state])) <= upper + 1e-13
    for i in range(1, n-2):
        j = i+1
        left = generator(x, range(j))
        right = generator(x, range(j, n))
        source, target = (1 << i)-1, (1 << (j+1))-1
        expected = 2/(x[j]-x[i])
        for site in (i, j):
            for k in range(n):
                if k not in (i, j):
                    expected *= sqrt(1+1/abs(x[site]-x[k]))
        assert abs((left @ right-right @ left)[target, source]) == pytest.approx(expected)
