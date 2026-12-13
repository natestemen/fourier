from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from gi_point_signal import (baseline_edge_law, collision, group, inv, mul,
                             pinching_fraction, point_counts, twirled_law)


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_pinching_survival_and_actual_flip_bias(m):
    ps = group(m)
    for s in ps[:6] + ps[-2:]:
        for i in range(m):
            for j, c in enumerate(point_counts(s, i)):
                assert c["rows"] == factorial(m-1)
                assert Fraction(c["survive"], c["rows"]) == (
                    1 if s[i] == j else Fraction(1, m-1))
                assert c["fixed"] == int(j == s[i])


@pytest.mark.parametrize("s", [(0, 1), (1, 2, 0), (2, 0, 1)])
def test_trace_distance_of_conditioned_density_by_diagonalization(s):
    ps = group(len(s))
    # Keep the banks and flip; no ideal "survival flag" is supplied.
    for j in range(len(s)):
        valid = [(x, y, c) for x in ps for y in ps for c in (0, 1)
                 if mul(inv(x), y)[0] == j]
        index = {w:i for i, w in enumerate(valid)}
        delta = np.zeros((len(valid), len(valid)))
        for k, (x, y, c) in enumerate(valid):
            v = (mul(y, inv(s)), mul(x, s), 1-c)
            if v in index:
                delta[index[v], k] = 1/len(valid)
        assert np.allclose(delta, delta.T)
        expected = .5 if s[0] == j else .5/(len(s)-1)
        assert np.abs(np.linalg.eigvalsh(delta)).sum()/2 == pytest.approx(expected)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_physical_baseline_and_two_copy_acceptance(m):
    for s in group(m):
        law = baseline_edge_law(s)
        bias = sum(law[i, s[i]] for i in range(m)) - Fraction(1, m)
        assert sum(law.values()) == 1
        assert bias == Fraction(1, 2*factorial(m))
        assert collision(law) - Fraction(1, m*m) == bias*bias/(m-1)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_asymmetric_sampler_after_two_independent_randomizations(m):
    ps = group(m)
    # Synthetic laws test the identity, not an implementable planted learner.
    family = {p: {((k+1) % m, p[k % m] if k % 3 else p[(k+1) % m]): 1}
              for k,p in enumerate(ps)}
    p_hit = Fraction(sum(int(p[i] == j) for p in ps for i,j in family[p]), len(ps))
    bias = p_hit - Fraction(1, m)
    for s in ps:
        law = twirled_law(s, family)
        for i in range(m):
            for j in range(m):
                assert law[i, j] == (p_hit/m if s[i] == j else (1-p_hit)/(m*(m-1)))
        assert collision(law) == Fraction(1, m*m) + bias*bias/(m-1)


def test_guards():
    with pytest.raises(ValueError):
        group(7)
    with pytest.raises(ValueError):
        point_counts((1, 1), 0)


@pytest.mark.parametrize("m", range(2, 7))
def test_batch_formula_against_enumerating_true_edges(m):
    ps = group(m)
    s = ps[-2]
    for k in range(m+1):
        stable = sum(g[:k] == mul(mul(s, inv(g)), s)[:k] for g in ps)
        assert pinching_fraction(m, k) == Fraction(stable, factorial(m))


@pytest.mark.parametrize("m,k,t", [(2, 1, 2), (3, 1, 3), (3, 2, 2), (3, 3, 1)])
def test_noisy_ensemble_moment_and_support_dimension(m, k, t):
    ps = group(m)
    xs = [(x,y,c) for x in ps for y in ps for c in (0,1)]
    idx = {v:i for i,v in enumerate(xs)}
    d = len(xs)
    sigmas = []
    f = pinching_fraction(m, k)
    for s in ps:
        signed = np.zeros((d,d))
        for i,(x,y,c) in enumerate(xs):
            xx, yy = mul(y, inv(s)), mul(x,s)
            if mul(inv(xx),yy)[:k] == mul(inv(x),y)[:k]:
                signed[idx[xx,yy,1-c],i] = 1
        sigma = (np.eye(d)+signed)/d
        assert np.linalg.matrix_rank(sigma) == d*(1-f/2)
        sigmas.append(sigma)
    moment = sum((d*np.trace(a@b))**t for a in sigmas for b in sigmas)/len(ps)**2-1
    assert moment == pytest.approx(float(((1+f)**t-1)/len(ps)))
