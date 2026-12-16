"""Characteristic, localization and padding checks for arbitrary endpoints."""
from cmath import log
from fractions import Fraction as F
from math import comb
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from square_sampler import dim  # noqa: E402
from streaming_induction import partitions, tableaux  # noqa: E402
from tableau_characteristics import (  # noqa: E402
    all_cuts, batch_sizes, binomial_flow, continuations, falling, fixed_laws,
    generator, prefix, rates, rational, row_divided_difference,
)


@pytest.mark.parametrize("m",range(1,13))
def test_exact_residues_jumps_and_generator(m):
    for part in partitions(m):
        shape = tuple(part)
        law = rates(shape)
        assert sum(rate for _,rate in law.values()) == m
        z = F(2*m+7,2)
        value = rational(shape,z)
        assert value == rational(shape,z,pad=3)
        assert value == z-sum(rate/(z-x) for x,(_,rate) in law.items())
        for x,(child,_) in law.items():
            assert rational(child,z)*(1-1/(z-x)**2) == value
        grad = (rational(shape,z+1)-rational(shape,z-1))/2
        assert generator(shape,z) == value*(grad-1)


def test_complex_characteristic_log_drift_and_bracket():
    for n in range(1,11):
        for part in partitions(n):
            shape = tuple(part)
            law = rates(shape)
            for z in (-2+4j,1+7j,3+5j):
                old = rational(shape,z)
                drift,bracket,control = -1.,0.,0.
                for x,(child,rate) in law.items():
                    b = log(rational(child,z))-log(old)
                    assert abs(b+log(1-1/(z-x)**2)) < 2e-14
                    drift += float(rate)*(b-1/(z-x)**2)
                    bracket += float(rate)*abs(b)**2
                    control += float(rate)/abs(z-x)**4
                assert abs(drift+1)<=2*control+1e-13
                assert bracket<=4*control+1e-13
                assert control <= old.imag/z.imag**3+1e-13


@pytest.mark.parametrize("n",range(1,10))
def test_fixed_size_restart_and_continuous_time_mode(n):
    for part in partitions(n):
        outer = tuple(part)
        for m,law in fixed_laws(outer):
            assert sum(law.values()) == 1
            for shape,p in law.items():
                assert p == F(dim(shape)*continuations(outer,shape),dim(outer))
        for u in (F(1,2),F(3,4)):
            dt,flow = binomial_flow(outer,u)
            assert dt == dict(flow)
        for m in range((n+1)//2,n):
            u = F(m,n)
            weights = [comb(n,k)*u**k*(1-u)**(n-k) for k in range(n+1)]
            assert weights[m] == max(weights)
            assert weights[m] >= F(1,n+1)


@pytest.mark.parametrize("n",range(1,13))
def test_localization_by_one_row_interpolation(n):
    for part in partitions(n):
        shape = tuple(part)
        r = max(shape[0],len(shape))
        for k in range(1,n+1):
            exact = F(continuations(shape,(k,)),dim(shape))
            assert exact == row_divided_difference(shape,k)
            assert exact == row_divided_difference(shape,k,2)
            assert exact*falling(n,k) <= comb(len(shape)-1+k,k)*(2*r)**k


@pytest.mark.parametrize("p,r",[(2,4),(3,3),(3,4),(4,2)])
def test_rectangular_cut_uses_rotated_reversed_suffix(p,r):
    words = set(tableaux((r,)*p))
    for m in range(p*r+1):
        seen = set()
        for shape,prob,block in all_cuts(p,r,m):
            assert all(prefix(word,m) == shape for word in block)
            assert F(len(block),len(words)) == prob
            assert not (block & seen)
            seen.update(block)
        assert seen == words


@pytest.mark.parametrize("p,r",[(1,17),(13,180),(127,127),(91,257)])
def test_public_batch_bound_for_sparse_and_dense_shapes(p,r):
    for n in (1,p,r,p*r//3,p*r-1,p*r):
        for scale in (1,2,5,16):
            schedule = list(batch_sizes(n,p,r,scale))
            assert sum(b for _,b in schedule) == n
            assert len(schedule)<=10*scale*r
            for m,b in schedule:
                assert 1<=b<=min(p,m)
                if b>1:
                    assert (b*scale*r)**2 <= n*m
                    assert (b*scale)**2 <= n-m+1
                    assert m-b+1>=m/2
