"""One fixed position copy, Cartan loading, and noisy projected intertwiners."""
from itertools import permutations
from math import factorial, sqrt

import numpy as np
import pytest

from experiments import merge_gauge as m
from experiments.frame_geometric import grid
from experiments.frame_tree import levels


@pytest.mark.parametrize("a,b", [((2,1),(1,)), ((2,1),(1,1)), ((2,1),(2,1))])
def test_single_copy_compression(a,b):
    n = sum(a)+sum(b)
    words = np.array(list(permutations(range(n))))
    swaps = grid(n)[1]
    j = m.frame(a,b)
    np.testing.assert_allclose(j.T@j, np.eye(j.shape[1]), atol=1e-13)
    prev = np.zeros((j.shape[1],)*2)
    for (p,x),(mask,center,cross) in zip(levels(words,swaps,0,sum(a),n),m.stages(a,b),strict=True):
        np.testing.assert_allclose(p[:,None]*j, j*mask, atol=1e-13)
        np.testing.assert_allclose(x@j, j@cross, atol=1e-13)
        np.testing.assert_allclose(cross*(mask[:,None]==mask), prev, atol=1e-13)
        within = np.diag(center-cross)
        np.testing.assert_allclose(within[:,None]*center, center*within, atol=1e-13)
        prev = cross


@pytest.mark.parametrize("a,b", [((2,1),(1,)), ((2,2),(1,)), ((2,),(2,))])
def test_cartan_dictionary_and_perturbed_twirl(a,b):
    g = 2.
    words,_ = m.pair(a,b)
    physical = m.induced(a,b)
    hidden = m.pairs_actions(words,g)
    t = m.scatter(a,b,g)
    np.testing.assert_allclose(t,m.scatter(a,b,g,True),atol=3e-8,rtol=0.)
    # Deliberate unitary error without a commutation promise.
    noise = np.exp(1j*np.linspace(-.017,.017,len(t)))
    weak = noise[:,None]*t
    avg = m.average(weak,physical,hidden)
    assert np.linalg.norm(avg-weak,2) < .05
    u,s,vh = np.linalg.svd(avg)
    assert min(s) > .99
    repaired = u@vh
    for x,y in zip(physical,hidden,strict=True):
        np.testing.assert_allclose(x@repaired, repaired@y, atol=3e-13)
    # The unique Cartan copy is known independently on physical permutations.
    gamma = tuple(x+y for x,y in zip(a,b+(0,)*(len(a)-len(b))))
    tab = m.tableaux(gamma)
    indices = [words.index(m.col_word(p)) for p in tab]
    phases = np.array([m.pair_phase(p,g) for p in tab])
    out = m.frame(a,b)@repaired[:,indices]*phases.conj()
    d = tab.index(m.col_tableau(gamma))
    target = np.stack([m.representation(gamma,w)[:,d] for w in permutations(range(1,sum(gamma)+1))])
    target *= sqrt(len(tab)/factorial(sum(gamma)))
    z = np.vdot(target,out)/len(tab)
    assert abs(abs(z)-1) < 1.e-12
    np.testing.assert_allclose(out,z*target,atol=1.e-12)


def test_multiplicity_two_after_twirl():
    a = b = (2,1)
    words,_ = m.pair(a,b)
    data = {m.rsk(w) for w in words}
    p = m.tableaux((3,2,1))[0]
    assert len({y for x,y in data if x == p}) == 2
    physical = m.induced(a,b)
    hidden = m.pairs_actions(words,.64)
    rng = np.random.default_rng(452)
    mat = rng.normal(size=(len(words),)*2)+1j*rng.normal(size=(len(words),)*2)
    projected = m.average(mat,physical,hidden)
    u,s,vh = np.linalg.svd(projected)
    assert min(s) > .01
    for x,y in zip(physical,hidden,strict=True):
        np.testing.assert_allclose(x@u@vh, u@vh@y, atol=3e-13)


def test_phased_column_doubling_with_two_mixed_suffixes():
    # One saved column of height three precedes a shape (2,1).
    g = 1.35
    p = (1,1,2)
    new = (1,2,1)

    def phased(rect):
        shape = m.shape_of_word(rect+p)
        basis = m.tableaux(shape)
        left = len(rect)
        right = len(p)
        h = tuple(range(right+1,left+right+1))+tuple(range(1,right+1))
        d = np.array([m.pair_phase(t,g) for t in basis])
        return basis,d.conj()[:,None]*m.representation(shape,h)*d

    phase = 1.
    for rect in [(1,2),(1,2,3)]:
        paths,op = phased(rect)
        col = op[:,paths.index(rect+p)]
        changed = np.zeros_like(col)
        ids = np.flatnonzero(abs(col)>1e-9)
        assert len(ids)>1
        for i in ids:
            t = paths[i]
            assert t[:len(p)] == p
            changed[paths.index(new+t[len(p):])] = phase*col[i]
        decoded = op.conj().T@changed
        phase = decoded[paths.index(rect+new)]
        assert abs(abs(phase)-1.) < 2e-13
