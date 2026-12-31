"""Check a fixed-band obstruction and the truncated residual in the product frame."""
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from experiments import merge_determinant as md, merge_product as mp
from experiments import merge_tradeoff as mt


@pytest.mark.parametrize("s", [.5, .9, 1.])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_tall_tail_against_direct_generator(s, m):
    k, a, nu, lam = mt.large_pair(3, m)
    j = k-sum(nu)
    h = j+m
    p = k/s**2
    den = np.prod([(p+h-x)*(p+j+1-x) for x in mp.cells(nu, lam)])
    raw = ((-1)**m*factorial(m-1)*sqrt(mp.falling(k-j, m)*mp.falling(p-j, m))
           *mp.deletion(nu, lam, a, a)*mp.gram(nu, a, a, p)/mp.gram(lam, a, a, p)
           *p/(den*s))
    assert mt.growing_entry(3, m, s) == pytest.approx(raw, rel=2e-13)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("s", [.5, 1.])
def test_wide_limits(m, s):
    rho = 1/(8*sqrt(1+s*s/4)*(1-s*s/4))
    limit = (-1)**m*s**(3*m-3)*rho**m/m
    ratios = [mt.growing_entry(d,m,s)/(4*d*d*limit) for d in (4,8,16,32)]
    assert abs(ratios[-1]-1) < .01
    assert abs(ratios[-1]-1) < abs(ratios[0]-1)


def test_projected_interaction_picture_on_low_holes():
    a = (6,2)
    n = sum(a)
    labels = md.channels(a, a)
    holes = np.array([n-sum(x) for x in labels])
    y = mp.transfer(a, a, 0.)
    expected, _ = mp.from_incidence(a, a, n)

    def truncated(cap):
        p = np.diag((holes <= cap).astype(float))

        def rhs(s, data):
            rot = expm(s*y)
            gen = p @ rot @ p @ (mp.transfer(a, a, s)-y) @ p @ rot.T @ p
            return (data.reshape(y.shape) @ gen).ravel()
        ode = solve_ivp(rhs, (0., 1.), np.eye(len(y)).ravel(), method="DOP853",
                        rtol=1e-10, atol=1e-12)
        assert ode.success
        result = ode.y[:, -1].reshape(y.shape) @ expm(y)
        return np.linalg.norm((result-expected)[:, holes <= 1], 2)

    assert truncated(6) < 1e-9
    assert truncated(5) < truncated(1)
