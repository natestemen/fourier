"""End-to-end amplitudes, path transfer and constant-success copy cleanup."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import box_balanced as bb  # noqa: E402
from box_channels import outputs, dimension  # noqa: E402
from box_decoder import gram  # noqa: E402
from crossed_rectangles import hook_density  # noqa: E402


@pytest.mark.parametrize('p,r',[(1,2),(2,1),(2,2),(3,1),(4,1)])
def test_complete_signed_transform(p,r):
    ins,outs,k = bb.balanced(p,r)
    assert k.shape==(dimension(p,r),)*2
    np.testing.assert_allclose(k,bb.young_reference(p,r,ins,outs),atol=3e-13,rtol=0)


@pytest.mark.parametrize('p,r',[(3,2),(2,4),(3,3)])
def test_two_projected_copies_and_total_orthogonality(p,r):
    _,_,k = bb.balanced(p,r)
    assert k.shape==(dimension(p,r),)*2
    np.testing.assert_allclose(k.T@k,np.eye(len(k)),atol=2e-12,rtol=0)


def test_residue_bound_on_interlacing_spectra():
    for u in [(),(20,), (1,)*16,(6,5,3,3,2,1),(5,5,5,5),(90,90,6,6,3,2,2),
              tuple(range(60,0,-1)), (50,)*46+(2,1)]:
        spec,weight = [],[]
        for i,v in enumerate(u+(0,)):
            if i and u[i-1]==v:
                continue
            a = list(u)+[0]
            a[i] += 1
            spec.append(v-i)
            weight.append(float(hook_density(tuple(filter(bool,a)))/hook_density(u)))
        assert sum(weight)==pytest.approx(1.)
        for i,c in enumerate(spec):
            assert sum(q/(a-c)**2 for a,q in zip(spec,weight,strict=True)
                       if a!=c) <= weight[i]*(1+1e-12)
            seed = np.sqrt(weight)
            seed[i] /= np.sqrt(6)
            seed /= np.linalg.norm(seed)
            final,hops,mag = bb.path_filter(spec,seed,c)
            assert min(hops)>=.5 and mag>=1/np.sqrt(7)-1e-14
            assert final[i]==1.


@pytest.mark.parametrize('p,r',[(2,1),(2,2),(3,2)])
def test_two_actual_kernel_transports(p,r):
    _,_,anc,x,y,_,p2 = bb._make_arrays(p,r)
    a,v = np.linalg.eigh(x)
    b,w = np.linalg.eigh(y)
    for t,k in outputs(p,r):
        nu,_ = bb.labels(p,r,t)
        for i,j in bb.contents(p,r,t):
            seed = anc[nu]
            for c,U,e in ((i,v,a),(j,w,b)):
                if U is w:
                    np.testing.assert_allclose(p2@seed,seed,atol=2e-12)
                out,hops,mag = bb.path_filter(e.round().astype(int),U.T@seed,c)
                assert min(hops)>.49 and mag>=1/np.sqrt(7)-1e-12
                seed = U@out
            np.testing.assert_allclose(x@seed,i*seed,atol=2e-11)
            np.testing.assert_allclose(y@seed,j*seed,atol=2e-11)


def test_last_constant_amplification():
    for p,r in [(1,4),(3,2),(5,4),(9,1)]:
        for t,k in outputs(p,r):
            g = gram(p,r,t)
            order = bb.contents(p,r,t)
            a = bb.premix(g,order)
            assert np.linalg.norm(a,2)<.5
            # Build normalized right output columns and undo the left exposure.
            w = bb._power(g,.5)
            post = np.kron(w,w)
            for s in range(k):
                for u in range(k):
                    x,y = order[u]
                    h = 1. if s==u else np.sqrt(1-1/(x-y)**2)
                    post[:,s*k+u] *= h/np.sqrt(k*g[u,u])
            np.testing.assert_allclose(post @ a,np.sin(np.pi/130)*np.eye(k*k),
                                       atol=1e-14,rtol=0)
