"""Independent physical, strip and spectral checks for the width-gap proposal."""
from itertools import combinations

import numpy as np
import pytest

from experiments import merge_angular as ma, merge_collective as mc
from experiments import merge_product as mp, merge_logarithm as ml
from experiments import merge_vacuum as mv, square_recoupling as sr


@pytest.mark.parametrize("k", [2, 3, 4])
def test_echo_no_leakage(k):
    ids, cols = mv.echo(k)
    for col, expected in zip(cols, mc.projected(k), strict=True):
        target = np.zeros_like(col)
        target[ids] = expected
        np.testing.assert_allclose(col, target, atol=1e-13)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("s", [.41, 1.])
def test_dummy_compression_and_weighted_step(k, s):
    for n in range(k+1):
        value = mv.vacuum(k, n, s)
        if n:
            step = mv.physical_step(k, n, s)
        for nu in sr.shapes(n):
            for a, b in ma.margin_pairs(k, nu):
                v = ma.carrier(k, nu, a, b)
                np.testing.assert_allclose(value @ v, mv.strip_value(a, nu, s)*v, atol=2e-12)
                if not n:
                    continue
                labels = mp.md.channels(a, b)
                d = ml.split_generator(a, b, s)[0][:, labels.index(nu)]
                goal = np.zeros_like(step @ v)
                for j, lam in enumerate(labels):
                    if d[j]:
                        goal += d[j]*ma.carrier(k, lam, a, b)
                z = k/s**2+k-n
                scale = np.sqrt(np.prod([1+1/((z-c)*(z+2-c)) for c in mp.cells(nu, ())]))
                np.testing.assert_allclose(scale*step @ v, goal, atol=2e-12)


def test_exact_strip_comparison():
    for m in range(1, 6):
        for ts in combinations(range(1, 9), m):
            actual, bound = mv.strip_average(ts)
            assert actual >= bound
            assert (actual == bound) == (m == 1)


@pytest.mark.parametrize("a,b", [((7, 2, 1), (8, 1, 1)), ((10,), (10,)),
                                  ((9, 4, 2, 1), (10, 4, 1, 1)), ((6, 3, 3), (6, 3, 3))])
@pytest.mark.parametrize("s", [.3, .88, 1.])
def test_noncommuting_reconstruction_and_long_tail(a, b, s):
    k = sum(a)
    d, log, correction = ml.split_generator(a, b, s)
    degree = min(a[0], b[0])
    w = s**3*d/k
    recovered = np.zeros_like(d, complex)
    bound = np.zeros_like(d)
    for m, power in enumerate(mv.hermitian_powers(w, degree), 1):
        direct = np.linalg.matrix_power(w, m)
        np.testing.assert_allclose(power, direct, atol=3e-13)
        recovered += (-1)**m*power/m
        bound += direct/m
    np.testing.assert_allclose(recovered-recovered.conj().T, log*s**3/k, atol=3e-13)
    assert np.all(np.abs(log+correction)*s**3/k <= bound+bound.T+2e-13)
    np.testing.assert_allclose(log+correction, -2*k/s**3*mp.connection(a, b, k/s**2),
                               atol=1e-10)


@pytest.mark.parametrize("k", [2, 3])
def test_physical_evolution_with_independent_compact_correction(k):
    from experiments import merge_flow as mf

    principal, corrected = mv.integrated(k)
    target = mf.rank_polar(k, 1/np.sqrt(k))
    assert np.linalg.norm(principal-target, 2) > .04
    assert np.linalg.norm(corrected-target, 2) < 1e-10
