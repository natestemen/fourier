"""Independent identities for the compressed loose-letter Fock walk."""
from functools import lru_cache, partial
from itertools import combinations_with_replacement, islice
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from box_channels import margin  # noqa: E402
import box_walk as w  # noqa: E402
import square_recoupling as sr  # noqa: E402


def _error(x,y):
    return max((abs(x.get(a,0)-y.get(a,0)) for a in x.keys()|y.keys()),default=0)


def _dot(x,y):
    return sum(u*y.get(k,0) for k,u in x.items())


def test_mixed_interlacing_including_negative_weights_and_ties():
    for a in combinations_with_replacement(range(-2,4),4):
        z = a[::-1]
        inc = [i for i in range(1,5) if w._dominant(w.step(z,i))]
        dec = [i for i in range(1,5) if w._dominant(w.step(z,-i))]
        matrix = np.array([[dict(w.pair_swap(z,i,-i))[-j,j] for j in dec] for i in inc])
        reverse = np.array([[dict(w.pair_swap(z,-j,j))[i,-i] for i in inc] for j in dec])
        assert np.linalg.norm(matrix.T-reverse)<1e-14
        assert np.linalg.norm(matrix@reverse-np.eye(len(inc)))<1e-14
        # The cup is preserved by swapping the two paired steps.
        up = np.sqrt([float(w._dim_ratio(z,i)) for i in inc])
        down = np.sqrt([float(w._dim_ratio(z,-j)) for j in dec])
        assert np.linalg.norm(matrix @ down-up)<1e-14


@pytest.mark.parametrize("p,r",[(1,3),(2,1),(2,2),(3,1),(4,3)])
def test_exposure_symmetry_and_jm_action(p,r):
    s = list(islice(w.initial(p,r),10))
    states = [w.expose(a,r) for a in s]
    for h in (1,2):
        assert np.linalg.norm(np.array([[_dot(x,y) for y in states] for x in states])
                              -np.eye(len(s)))<1e-12
        for v in states:
            for slot in range(h):
                left = w.apply(partial(w.jm,r=r,axis=0,slot=slot),v)
                right = w.apply(partial(w.jm,r=r,axis=1,slot=slot),v)
                assert _error(left,right)<1e-12
            if h==2:
                swapped = w.apply(partial(w.swap,r=r,axis=1),
                                  w.apply(partial(w.swap,r=r,axis=0),v))
                assert _error(v,swapped)<1e-12
        if h==1:
            states = [w.apply(partial(w.expose,r=r),v) for v in states]


@pytest.mark.parametrize("p,r",[(1,3),(2,1),(2,2),(3,2)])
def test_cup_matches_old_same_colour_content(p,r):
    for initial in w.initial(p,r):
        for state in w.expose(initial,r):
            for axis in (0,1):
                c = state.marks[0][axis]
                cap = w.cup(state,r,axis,0,c)
                jm = w.side_jm(state,r,axis,0,c)
                jm[state]=jm.get(state,0)+p-r
                assert _error(cap,{k:u/p for k,u in jm.items()})<1e-12


@pytest.mark.parametrize("p,r",[(1,2),(2,1),(2,2),(3,1),(4,1)])
def test_physical_casimir_moments_from_signed_young(p,r):
    """Averaging the last positional swap sum gives twice total content per slot."""
    shape = margin(p,r)

    @lru_cache(None)
    def embedded(a,b):
        v = np.zeros(sr.dim(shape))
        idx = sr._cat((),a,shape).reshape(sr.dim(a),-1)[0]
        v[idx] = sr.subduction(a,b,shape)[0][:,0]
        return v

    @lru_cache(None)
    def flip(a,b):
        permutation = tuple(range(sum(b),sum(shape)))+tuple(range(sum(b)))
        u = embedded(b,a) @ sr.action((),shape,permutation) @ embedded(a,b)
        assert abs(abs(u)-1)<1e-11
        return round(u)

    sv = {tuple(tuple(filter(bool,t)) for t in s.corners):s for s in w.initial(p,r)}
    ins,outs,k = sr.kernel(*((shape,)*4))
    signs = np.array([1 if i.xi==i.eta else flip(i.kappa,i.xi)*flip(i.kappa,i.eta)
                      for i in ins])
    k = k*signs
    casimir = np.array([sum(x*(x-1-2*j)/2 for j,x in enumerate(v.t))/(p*r+1)
                        for v in outs])
    vectors = [w.expose(sv[i.kappa,i.eta,i.xi,i.omega],r) for i in ins]
    jm = [w.apply(partial(w.jm,r=r,axis=0),v) for v in vectors]
    moments = np.array([[_dot(x,y) for y in vectors] for x in jm])
    np.testing.assert_allclose(moments,k.T @ (casimir[:,None]*k),atol=1e-12,rtol=0)
