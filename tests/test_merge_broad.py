"""Sparse Pieri inverse and binary invariant-line checks."""
from itertools import permutations

import numpy as np
import pytest

from experiments import merge_broad as mb, pieri_stream as ps, square_recoupling as sr


@pytest.mark.parametrize("shape,k", [((),4), ((1,),4), ((2,),3), ((1,1),3),
                                     ((2,1),2), ((2,2),1)])
def test_port_inverse_and_occupancy(shape, k):
    links, obs, order, dim = mb.ports(shape, k)
    n = len(order)
    assert np.all(links[order[:,None] <= order] == 0)
    result = np.linalg.inv(np.eye(n)-links)
    predicted = np.eye(n)+(obs @ obs.T)*(order[:,None] > order)
    np.testing.assert_allclose(result, predicted, atol=2e-12)
    assert np.linalg.norm(obs,2)**2 <= 2*sum(shape)+2+1e-12
    np.testing.assert_allclose(result[-dim:, :dim], ps.direct(shape,k,1), atol=2e-12)


@pytest.mark.parametrize("shape,k", [((1,),19), ((2,),10), ((2,1),5), ((2,2),2)])
def test_idle_probabilities(shape, k):
    layers, factors = mb.steps(shape,k)
    for i, op in enumerate(factors):
        np.testing.assert_allclose(op.T @ op, np.eye(len(op)), atol=1e-12)
        nonstar = np.array([bool(state[2][0]) for state in layers[i]])
        lower = np.array([state[1][-1] != 1 for state in layers[i+1]])
        first_from_old = op[~lower][:, nonstar]
        lower_from_star = op[lower][:, ~nonstar]
        bound = min(1,4*(sum(shape)+1)/(i+1))
        assert np.max((first_from_old**2).sum(axis=1),initial=0) <= bound+1e-12
        assert np.max((lower_from_star**2).sum(axis=0),initial=0) <= bound+1e-12
        for old,prefix,tape in layers[i]:
            if tape[0] == 0:
                amp = next(val for (_,out,_),val in mb.emit(old,prefix,tape) if out[-1] == 1)
                assert amp > 0
                assert amp**2 == pytest.approx(mb.idle(old,mb.shapes(prefix)))


@pytest.mark.parametrize("a,b,q", [(2,2,1), (2,2,2), (3,2,1), (3,2,2), (2,3,0)])
def test_binary_run_reset(a,b,q):
    n = a+b
    tau = (n-q,q) if q else (n,)
    z = mb.dense_line(a,b,q)
    seed = mb.dense_line(n-q,q,q)
    assert np.count_nonzero(seed) == 1
    assert np.linalg.norm(z) == pytest.approx(1)
    order = [sr.words((),tau).index(w) for w in ps.tableaux(tau)]
    reps = [sr.action((),tau,perm)[np.ix_(order,order)] for perm in permutations(range(n))]
    left = np.stack([z @ rep for rep in reps])
    right = np.stack([seed @ rep for rep in reps])
    # Changing the binary frequency replaces just the image index.
    for u, v, vector, carrier in [(a,b,z,left), (n-q,q,seed,right)]:
        direct = ps.direct((u,),v,1)
        inputs, outputs = ps.bases((u,),v,1)
        for i,perm in enumerate(permutations(range(n))):
            mask = tuple(j+1 for j,x in enumerate(perm) if x >= u)
            col = inputs.index((mask,(1,)*u))
            expected = direct[[j for j,(lam,_) in enumerate(outputs) if lam == tau],col]
            scale = np.sqrt(len(vector)/len(inputs))
            np.testing.assert_allclose(scale*carrier[i], expected, atol=2e-11)


@pytest.mark.parametrize("q", [1, 2])
def test_binary_reset_with_sparse_suffix_and_placement(q):
    # The dense S4 acts on a prefix in a larger irrep with an arbitrary
    # outside tableau path. Change just the prefix image line and restore it
    # by a subword operation after moving the two spare names into place.
    target = (3,2,1)
    tau = (4-q,q)
    order = [sr.words((),tau).index(w) for w in ps.tableaux(tau)]
    old = mb.dense_line(2,2,q)
    new = mb.dense_line(4-q,q,q)
    permutations4 = list(permutations(range(4)))
    small = [sr.action((),tau,g)[np.ix_(order,order)] for g in permutations4]
    a = np.stack([old @ m for m in small])
    b = np.stack([new @ m for m in small])
    restore = len(old)/len(small)*a @ b.T
    for suffix in sr.words(tau,target):
        rows = [sr.words((),target).index(w+suffix) for w in ps.tableaux(tau)]
        for placement in [(4,0,5,1,2,3), (0,1,2,3,5,4)]:
            actions = [sr.action((),target,tuple((g+(4,5))[i] for i in placement))[rows]
                       for g in permutations4]
            before = np.stack([old @ m for m in actions])
            after = np.stack([new @ m for m in actions])
            np.testing.assert_allclose(restore @ after, before, atol=2e-11)
