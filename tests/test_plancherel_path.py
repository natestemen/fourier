"""Exact checks for the reflected Plancherel path sampler and its target state."""
from fractions import Fraction as F
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plancherel_path import (  # noqa: E402
    acceptance, accepted, complement, dim, growth, path_probability, proposal,
    regularized, second_moments, shapes,
)
from seed_both import reference  # noqa: E402
from square_sampler import reverse_paths, walk_paths  # noqa: E402
from streaming_induction import fourier_basis  # noqa: E402


@pytest.mark.parametrize("side",range(1,6))
def test_complement_walk_and_acceptance_at_all_square_shapes(side):
    for m in range(side**2):
        for shape in shapes(m):
            if len(shape)>side or (shape and shape[0]>side):
                continue
            law = proposal(shape,side)
            q = growth(shape)
            assert sum(law.values()) == sum(q.values()) == 1
            assert set(law)<=set(q)
            for x,p in q.items():
                assert law.get(x,0) == p*F(side**2-x*x,side**2-m)
                a = acceptance(side,m,x)
                assert 0<=a<=1
                if 2*abs(x)<=side:
                    assert law[x]*a == p/2
            if all(2*abs(x)<=side for x in q):
                assert sum(accepted(shape,side).values()) == F(1,2)


@pytest.mark.parametrize("m",range(16))
def test_exact_second_moment_by_content(m):
    lhs,rhs = second_moments(m)
    assert dict(lhs) == dict(rhs)
    assert max(lhs.values()) <= F(1,m+1)


def test_regularized_resolvent_and_pointwise_lower_bound():
    for m in range(14):
        for shape in shapes(m):
            q = growth(shape)
            for x in range(-m-1,m+2):
                real,neg_imag,mod_sq = regularized(shape,x)
                assert mod_sq == real**2+neg_imag**2
                assert mod_sq >= neg_imag**2 >= q.get(x,0)**2


@pytest.mark.parametrize("shape,side",[((),3),((1,),3),((2,1),4),((2,2),4)])
def test_accepted_tape_given_output_corner(shape,side):
    comp = complement(shape,side)
    forward = dict(walk_paths(comp))
    q = growth(shape)
    # The rejection count is geometric and independent of the accepted corner.
    # Conditional on this corner, the final path has the reverse GNW law.
    fail = {path:p*(1-acceptance(side,sum(shape),path[-1][0]-path[-1][1]))
            for path,p in forward.items()}
    assert sum(fail.values()) == F(1,2)
    for x,p in q.items():
        final = {path:w*acceptance(side,sum(shape),x) for path,w in forward.items()
                 if path[-1][0]-path[-1][1] == x}
        row = next(iter(final))[-1][0]
        reverse = dict(reverse_paths(comp,row))
        assert sum(reverse.values()) == 1
        assert final == {path:w*p/2 for path,w in reverse.items()}
        for k in range(4):
            assert sum(fail.values())**k*sum(final.values()) == p/2**(k+1)


@pytest.mark.parametrize("n",range(1,7))
def test_growth_paths_give_identity_fourier_column(n):
    amplitudes = []
    for shape,left,right in fourier_basis(n):
        if left!=right:
            amplitudes.append(0.)
            continue
        endpoint,p = path_probability(left,2*n)
        assert endpoint == shape
        assert p == F(dim(shape),factorial(n))
        amplitudes.append(sqrt(p))
    np.testing.assert_allclose(amplitudes,reference(n)[:,0],atol=2e-14,rtol=0)


@pytest.mark.parametrize("m",range(11))
def test_arbitrary_start_upward_characteristics(m):
    from cmath import log
    from plancherel_path import addable, cauchy, growth_generator

    for shape in shapes(m):
        z = F(2*m+7,2)
        old = cauchy(shape,z)
        for x,child in addable(shape).items():
            assert cauchy(child,z)*(1-1/(z-x)**2) == old
        # Exact generator at unit rate. The sign comes from 1/(z-x).
        grad = (cauchy(shape,z+1)-cauchy(shape,z-1))/2
        assert growth_generator(shape,z) == -old*grad

        law = growth(shape)
        for z in (-3+5j,2+6j):
            old = cauchy(shape,z)
            assert old.imag<0
            drift,bracket,control = 0.,0.,0.
            for x,child in addable(shape).items():
                b = log(cauchy(child,z))-log(old)
                assert abs(b+log(1-1/(z-x)**2))<2e-14
                # The continuous term on dz/ds = F_s(z) is F'_s(z).
                drift += float(law[x])*(b-1/(z-x)**2)
                bracket += float(law[x])*abs(b)**2
                control += float(law[x])/abs(z-x)**4
            assert abs(drift)<=2*control+1e-13
            assert bracket<=4*control+1e-13
            assert control<=-old.imag/z.imag**3+1e-13


@pytest.mark.parametrize("start",[(1,),(4,),(2,2),(3,2,1),(6,1,1,1),(5,3,2,2)])
def test_arbitrary_prefix_extension_law(start):
    from plancherel_path import extension_paths
    from tableau_characteristics import continuations

    m = sum(start)
    for steps in range(5):
        masses = {}
        for end,path,p in extension_paths(start,steps):
            assert len(path) == steps
            assert p == F(factorial(m)*dim(end),factorial(m+steps)*dim(start))
            masses[end] = masses.get(end,F(0))+p
        assert sum(masses.values()) == 1
        for end,mass in masses.items():
            assert mass == F(continuations(end,start)*factorial(m)*dim(end),
                             factorial(m+steps)*dim(start))
