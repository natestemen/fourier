"""Check the product split, the phase walk, corrupted cubes and traffic voting."""
from itertools import product
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from blade_correction import (  # noqa: E402
    cube_correction, decode, factorization, majority_wrong, max_traffic,
    quadratic, quotient_signal, row_supports, schedule, traffic_bound,
    voted_matching, walk_error,
)
from blade_weak import pairs, transport  # noqa: E402


@pytest.mark.parametrize("n",range(1,5))
def test_factorization_in_young_coordinates(n):
    split,want,g = factorization(n)
    np.testing.assert_allclose(split,want,rtol=0,atol=2e-14)
    np.testing.assert_allclose(split.conj().T @ split,np.eye(len(g)),atol=2e-14)


@pytest.mark.parametrize("nbad",range(6))
def test_complement_and_adversarial_average_errors(nbad):
    bad = Random(101+nbad).sample(range(24),nbad)
    b,truth = quotient_signal(4,bad)
    np.testing.assert_allclose(b,np.diag(b.diagonal()),atol=1e-13)
    assert np.min((b.diagonal()*truth).real) >= 1-4*nbad/24-1e-13


@pytest.mark.parametrize("b",[-1.,-.84,-.6,-.1,.26,.41,.6,.81,1.])
def test_spectral_amplification_including_clean_work(b):
    for l in (1,3,7):
        expected = 2*np.sqrt(majority_wrong(b,l))
        assert abs(walk_error(b,l)-expected) < 2e-11
        assert expected <= 2*np.exp(-l*b*b/4)


@pytest.mark.parametrize("seed",range(6))
def test_corrupted_quadratic_from_seven_random_locations(seed):
    rng = Random(222+seed)
    packet = schedule(16)[seed]
    m = transport(pairs(16),rng.sample(range(16),16))
    values = [quadratic(m,packet,i) for i in range(256)]
    corrupt = values[:]
    for t in rng.sample(range(256),8):
        corrupt[t] ^= 1
    failures = 0
    for t in range(256):
        for _ in range(12):
            d = [rng.randrange(256) for _ in range(3)]
            assert cube_correction(values,t,d)==values[t]
            failures += cube_correction(corrupt,t,d)!=values[t]
    assert failures < 256*12*.27


def test_all_directions_on_a_small_binary_cube():
    values = [((i&1)*((i>>1)&1)+(i>>2))%2 for i in range(8)]
    for t,a,b,c in product(range(8),repeat=4):
        assert cube_correction(values,t,[a,b,c])==values[t]


@pytest.mark.parametrize("n",[16,32,48,64])
def test_sparse_row_formula_and_votes(n):
    rng = Random(108+n)
    h = rng.sample(range(n),n)
    m = transport(pairs(n),h)
    for packet in schedule(n):
        assert row_supports(m,packet,True)==row_supports(m,packet)
    assert decode(h,literal=True)==tuple(h)


@pytest.mark.parametrize("stride",[1,3,5,7,9,11,13,15])
def test_matching_with_two_vertices_per_block_and_cancellation(stride):
    # Nine blocks realize the upper load of two on every other block.
    m = [-1]*144
    for i in range(9):
        for j in range(i):
            for a in range(2):
                u = 16*i+(stride*(2*j+a))%16
                v = 16*j+(stride*(2*(i-1)+a))%16
                m[u],m[v] = v,u
    assert max_traffic(m)==2
    got,votes = voted_matching(m)
    assert got==tuple(m)
    for i,t in enumerate(votes):
        assert t[m[i]] >= 7
        assert max((v for j,v in t.items() if j!=m[i]),default=0) <= 3


def test_failure_bound_and_fixed_threshold():
    for n in [2**18,2**19,2**20,2**22]:
        assert 3*traffic_bound(n)+672*2e-5+.01 < 1/8


@pytest.mark.parametrize("dim",[2,5,8])
def test_destructive_measurement_to_clean_rotation(dim):
    from scipy.linalg import expm
    rng = np.random.default_rng(123+dim)
    a = rng.uniform(-1,1,dim)
    c,s = np.diag(np.sqrt((1+a)/2)),np.diag(np.sqrt((1-a)/2))
    # Destroy the label by separate dense rotations in each reported branch.
    v,w = [np.linalg.qr(rng.normal(size=(dim,dim)))[0] for _ in range(2)]
    u = np.block([[v@c,-v@s],[w@s,w@c]])
    z = np.diag([1]*dim+[-1]*dim)
    r = u.T @ z @ u
    h = (r+z@r@z)/2
    np.testing.assert_allclose(h[:dim,:dim],np.diag(a),atol=1e-14)
    np.testing.assert_allclose(h[dim:,:dim],0,atol=1e-14)
    y = np.array([[0,-1j],[1j,0]])
    action = expm(-1j*np.pi/4*np.kron(np.eye(2*dim)-h,y))
    for i in range(dim):
        out = action[:,2*i]
        assert abs(abs(out[2*i+1])**2-np.sin(np.pi*(1-a[i])/4)**2)<1e-13
        assert np.linalg.norm(np.delete(out,[2*i,2*i+1]))<1e-13
