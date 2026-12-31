"""Independent finite checks for the harmonic reset and physical count gate."""
from math import factorial, prod

import numpy as np
import pytest

from experiments.color_flag import suffix_moment
from experiments.color_harmonic import (
    embed, flat_moments, gain_blocks, occupations, radial, replace_one, trace,
)


@pytest.mark.parametrize("q,u", [(2, 4), (3, 3), (4, 2), (7, 3)])
def test_harmonic_states(q, u):
    for total in range(u+1):
        for r in occupations(q-1, total):
            v = radial(u, r)
            assert abs(sum(x*x for x in v.values())-1) < 1.e-13
            assert max(map(abs, trace(v).values()), default=0.) < 1.e-13


@pytest.mark.parametrize("q,u,d", [(2, 3, 3), (3, 2, 2), (3, 2, 5), (4, 1, 4)])
def test_signed_physical_gate(q, u, d):
    """Include the cofactor signs and compare against actual slot replacements."""
    theta = (d,)*(q-1)+(0,)
    incoming = embed(radial(u, (0,)*(q-1)))
    direct = {}
    normalized = {}
    for total in range(u+1):
        for r in occupations(q-1, total):
            v = incoming
            for i, count in enumerate(r):
                for j in range(count):
                    v = replace_one(v, q, i)/(j+1)
            w = float(suffix_moment(theta, r))
            direct[r] = (-1)**total*np.sqrt(w)*v
            m = factorial(u)//factorial(u-total)*prod(u+q-1+j for j in range(total))
            m /= prod(q-1+j for j in range(total))*prod(factorial(x) for x in r)
            normalized[r] = (-1)**total*np.sqrt(w*m)*embed(radial(u, r))
    scale = np.linalg.norm(list(direct.values()))
    for r, v in direct.items():
        np.testing.assert_allclose(normalized[r]/scale, v/scale, atol=2.e-13)


@pytest.mark.parametrize("q,u", [(2, 3), (3, 2), (4, 2), (5, 2), (3, 3)])
def test_gain_all_harmonic_weights(q, u):
    for weight, casimir, gain in gain_blocks(q, u):
        s = sum(max(0, x) for x in weight)
        deficit = u-s
        np.testing.assert_allclose(casimir, deficit*(u+s+q-1)*np.eye(len(gain)),
                                   atol=2.e-12)
        lo, hi = np.linalg.eigvalsh(gain)[[0, -1]]
        assert lo >= deficit*(u+s+q-1)/(q*(u+s+1))-1.e-12
        assert hi <= deficit+1.e-12


@pytest.mark.parametrize("q,u", [(2, 5), (3, 4), (4, 3)])
def test_flat_occupation_moments(q, u):
    for counts in occupations(q, u):
        for k in range(1, u+1):
            actual, expected = flat_moments(counts, k)
            assert abs(actual-expected) < 1.e-10
            assert expected <= factorial(k)*(u/q)**k+1.e-12


@pytest.mark.parametrize("q,t,d,u,c", [
    (2, 1, 1, 1, 0), (3, 1, 1, 1, 0), (4, 1, 1, 1, 0),
    (2, 2, 2, 2, 0), (3, 2, 2, 2, 0), (3, 2, 1, 1, 0),
    (3, 1, 2, 1, 1), (3, 2, 2, 0, 1), (4, 2, 2, 2, 0),
    (3, 2, 3, 2, 0), (2, 3, 3, 3, 0),
])
def test_column_reading_seed_with_old_factor(q, t, d, u, c):
    """Full comparison with the independent signed inverse at every table."""
    from experiments.color_harmonic import entrance, joint, physical_inverse
    args = q, t, d, u, c
    assert abs(sum(v*v for _, v in entrance(*args))-1.) < 1.e-13
    actual = joint(*args)
    expected = physical_inverse(*args)
    assert abs(sum(x*x for x in actual.values())-1.) < 1.e-13
    assert max(abs(actual.get(k, 0)-expected.get(k, 0))
               for k in actual.keys() | expected.keys()) < 2.e-12


@pytest.mark.parametrize("q,u,d", [(3, 2, 5), (4, 2, 3), (5, 2, 2), (3, 4, 4)])
def test_joint_raising_equations(q, u, d):
    """Every old and tail root cancels, for all count allocations simultaneously."""
    from math import comb, sqrt
    from experiments.color_harmonic import generator
    from experiments.color_spherical import radial_probability
    states = [(a, b) for a in occupations(q, u) for b in occupations(q, u)]
    amps = {}
    for total in range(u+1):
        scale = sqrt(radial_probability(q-1, d, u, total)/comb(q-2+total, total))
        for r in occupations(q-1, total):
            state = radial(u, r)
            amps[r+(d-total,)] = scale*np.array([state.get(ab, 0.) for ab in states])
    for i in range(q-1):
        op = generator(states, i, i+1)
        for alpha, column in amps.items():
            residual = op @ column
            if alpha[i+1]:
                previous = list(alpha)
                previous[i] += 1
                previous[i+1] -= 1
                residual -= sqrt((alpha[i]+1)*alpha[i+1])*amps.get(tuple(previous), 0.)
            np.testing.assert_allclose(residual, 0., atol=1.e-13)


@pytest.mark.parametrize("p,u", [(2, 1), (2, 3), (2, 6), (3, 2), (3, 4), (4, 3)])
def test_two_plateau_overlap_from_independent_transfers(p, u):
    """Repeated normalized root applications versus the commutator identity."""
    from experiments.color_harmonic import apply_root, exchange_vector, stack_overlap
    theta = (2*u,)*(p-1)+(u, 0)
    source, actual = stack_overlap(p, u)
    assert abs(source[0, 1]) < 1.e-11
    assert source[1, 1] > 0.
    initial = exchange_vector(p, u)
    direct = np.zeros((2, 2))
    for total in range(u+1):
        for r in occupations(p, total):
            a, b = initial
            for i, count in enumerate(r):
                for _ in range(count):
                    a, b = apply_root(a, i, p), apply_root(b, i, p)
            weight = float(suffix_moment(theta, r))/prod(factorial(k)**2 for k in r)
            rows = np.array([(a.get(k, 0.), b.get(k, 0.)) for k in a.keys() | b.keys()])
            direct += weight*(rows.T @ rows)
    np.testing.assert_allclose(actual, direct, rtol=1.e-12)


def test_two_plateau_overlap_grows():
    from experiments.color_harmonic import stack_overlap
    for t, expected in [(2, .562392), (4, .812100), (8, .963955),
                        (16, .996659), (32, .999681)]:
        _, b = stack_overlap(2, t)
        assert abs(b[0, 1]/np.sqrt(b[0, 0]*b[1, 1])-expected) < 5.e-7
