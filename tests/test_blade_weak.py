from itertools import combinations
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from blade_weak import (  # noqa: E402
    decode_syndrome, modulus, pairs, recover_h, recover_matching,
    spectral_masses, syndrome, templates, tests_for_cycle as packet_cover,
    transport, weight_phase,
)


@pytest.mark.parametrize("n",[2,4,6,8,10])
def test_vacuum_predicate(n):
    from spin_phase import blade, gamma
    g = gamma(n)
    for selected in combinations(range(n),n//2):
        state = blade(g,sum(1 << i for i in selected))[:,0]
        z = [int(i in selected) for i in range(n)]
        word = sum((z[2*i]^z[2*i+1]) << (n//2-1-i) for i in range(n//2))
        assert abs(abs(state[word])-1) < 1e-12
        assert (n//2-word.bit_count())%4 == 2*weight_phase(pairs(n),z)


@pytest.mark.parametrize("n",range(8,84,2))
def test_logarithmic_gray_packet_cover(n):
    target = {(i,j) for i,j in combinations(range(n),2) if 2 <= j-i <= n-2}
    found = set()
    for packet in packet_cover(n):
        assert len(set(packet)) == len(packet)
        assert all((i+1)%n not in packet for i in packet)
        found.update(combinations(sorted(packet),2))
    assert found == target


@pytest.mark.parametrize("bits",range(3,8))
def test_two_sparse_field_code(bits):
    p = modulus(bits)
    for a,b in combinations(range(1 << bits),2):
        decoded = decode_syndrome(syndrome(a,p)^syndrome(b,p),p)
        assert decoded == tuple(x-1 for x in (a,b) if x)


@pytest.mark.parametrize("n",[8,10,12,14,16,18,22,32,50])
def test_unknown_linear_phases_in_matching_read(n):
    rng = Random(219+n)
    h = rng.sample(range(n),n)
    test = [transport(m,h) for m in templates(n)]
    observed = [recover_matching(m,rng.getrandbits(n)) for m in test]
    assert observed == test
    assert recover_h(*observed) == tuple(h)


@pytest.mark.parametrize("n",[4,6,8,10])
def test_weight_channel_second_moment(n):
    k = n//2
    mass = spectral_masses(n)
    assert abs(mass.sum()-1) < 1e-12
    assert np.max(mass[1::2]) < 1e-12
    r = np.arange(k,-1,-1)
    assert abs(mass @ (r*(r+1)) - (k-k*k/((n-1)*(n-3)))) < 1e-11


@pytest.mark.parametrize("k",[2,3,4,5])
def test_column_reading_and_singlet_signs(k):
    from streaming_induction import tableaux, young_generator
    i = tableaux((k,k)).index((1,2)*k)
    x = np.eye(len(tableaux((k,k))))[:,i]
    for j in range(1,2*k,2):
        np.testing.assert_allclose(young_generator((k,k),j) @ x,-x,atol=1e-13)
    # Across all allowed product cuts, mates are opposite and all
    # nonmates have collision probability exactly 1/2.
    choices = np.arange(1 << k)[:,None]
    y = 1-2*((choices >> np.arange(k)) & 1)
    z = np.stack([y,-y],axis=-1).reshape(1 << k,2*k)
    np.testing.assert_allclose(z.T @ z / (1 << k),
                               np.eye(2*k)-np.eye(2*k)[list(pairs(2*k))])


@pytest.mark.parametrize("k",[4,8])
def test_blurred_words_without_an_exact_hit(k):
    from itertools import product
    cuts = []
    for a,b in product(combinations(range(0,2*k,2),k//4),
                       combinations(range(1,2*k,2),3*k//4)):
        word = -np.ones(2*k)
        word[list(a+b)] = 1
        cuts.extend([word,-word])
    z = np.stack(cuts)
    target = np.array([-1,1]*k)
    assert np.all(np.abs(z @ target) == k)
    alpha = np.mean((z @ target / (2*k))**2)
    off = np.where(np.outer(target,target)>0,(k*alpha-1)/(k-1),-alpha)
    np.fill_diagonal(off,1)
    np.testing.assert_allclose(z.T @ z / len(z),off,atol=1e-13)


@pytest.mark.parametrize("k",range(2,32))
def test_single_sector_second_and_fourth_moments(k):
    j = np.arange(k+1,dtype=float)
    x = 2*j-k
    off = (k-j[:-1])*(j[:-1]+1)
    sym = np.diag(-j**2-(k-j)**2)+np.diag(off,1)+np.diag(off,-1)
    vals, eigen = np.linalg.eigh(sym)
    np.testing.assert_allclose(vals[::-1],-j*(2*k+1-j),atol=1e-11)
    def b(i):
        if i <= 0 or i > k:
            return 0
        m = (k+1-i)**2
        return m*((k+1)**2-m)/(4*m-1)
    for t, column in enumerate(eigen.T[::-1]):
        two = b(t)+b(t+1)
        four = two**2 + b(t)*b(t-1) + b(t+1)*b(t+2)
        assert two >= t*k/4
        np.testing.assert_allclose((column**2) @ np.stack([x**2,x**4]).T,
                                   [two,four],rtol=1e-11,atol=1e-11)
