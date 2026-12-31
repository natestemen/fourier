"""KZ angle, compressed paths, and end-to-end checks on small repeated couplings."""
import numpy as np
import pytest

from experiments import merge_marked as mm
from experiments import box_channels as bc, box_decoder as bd


@pytest.mark.parametrize("p,r,a", [
    (1,4,(2,)), (2,3,(2,1)), (3,5,(3,2,2)), (4,2,(2,1)),
])
def test_determinant_complement_phase(p, r, a):
    g = .51
    b = bc._dual(bc._pad(a,p),r)
    factors = [mm.edge(g,a,r-p-x)**2*np.exp(-1j*mm.h(g,x)) for x in mm.cells(b)]
    assert mm.complement(g,p,r,a)==pytest.approx(np.prod(factors), abs=1.e-12)


@pytest.mark.parametrize("height,shift,g",[(3,1,.17),(5,2,.74),(7,6,.29)])
def test_first_mark_gamma_formula(height,shift,g):
    from scipy.special import loggamma

    w = np.array([np.sqrt((1+shift/height)/2),-np.sqrt((1-shift/height)/2)])
    actual = w@mm.associator(g,np.diag([-shift,shift]),height*np.outer(w,w))[:,0]
    terms = loggamma(1+1j*g*np.array([height,2*shift,shift,height+shift]))
    expected = w[0]*np.exp(sum(terms[:2])-sum(terms[2:]))
    assert actual==pytest.approx(expected, abs=1.e-9)


@pytest.mark.parametrize("p,r,a,g", [
    (2,1,(1,),.42), (3,2,(2,1),.22), (4,5,(4,3,1),.15), (5,4,(4,3,2,1),.09),
    (4,7,(),.11), (3,5,(5,5,5),.22),
])
def test_hypergeometric_rank_one_kz(p,r,a,g):
    y,z=mm.rank_one(p,r,a)
    trial=mm.associate_rank_one(g,p,r,a)
    phases=np.array([mm.connection_angle(g,p,y,z,t) for t in y])
    np.testing.assert_allclose(trial,abs(trial)*np.exp(1j*phases), atol=1.e-9,rtol=0.)
    assert np.linalg.norm(trial)==pytest.approx(1.,abs=1.e-9)


@pytest.mark.parametrize("p,r", [(1,2),(2,1),(3,3),(4,5),(5,4)])
def test_two_letter_basis(p,r):
    for t,d in bc.outputs(p,r):
        paths,x,y=mm.two_letters(p,r,t)
        assert len(paths)<=8
        np.testing.assert_allclose(x@y,y@x,atol=2.e-14)
        np.testing.assert_allclose(x@x,np.eye(len(paths)),atol=2.e-14)
        np.testing.assert_allclose(y@y,np.eye(len(paths)),atol=2.e-14)
        levels,proj,overlap=mm.second_frame(p,r,t)
        assert d<=len(levels)<=4
        np.testing.assert_allclose(proj,overlap.T@overlap,atol=2.e-14)
        np.testing.assert_allclose(overlap@overlap.T,np.eye(d),atol=2.e-14)
        nu,orders=bd.labels(p,r,t)
        ix=[next(k for k,path in enumerate(paths) if path[:2]==o) for o in orders]
        penultimate=(np.eye(len(x))+x)/2
        both=penultimate@(np.eye(len(y))+y)/2
        np.testing.assert_allclose(both[np.ix_(ix,ix)],bd.gram(p,r,t),atol=2.e-14)


@pytest.mark.parametrize("p,r,g",[(2,1,.40),(2,1,1.35),(2,1,2.35),(2,1,4),(2,1,5),
                                  (3,1,.68),(2,2,.68)])
def test_crystal_connection_with_nontrivial_lr_copies(p,r,g):
    inputs,outputs,actual=mm.compare(g,p,r,unitary=True)
    leading=mm.permutation(p,r,inputs,outputs)
    np.testing.assert_allclose(leading.T@leading,np.eye(len(inputs)))
    np.testing.assert_allclose(actual.conj().T@actual,np.eye(len(inputs)),atol=1.e-6)
    assert np.linalg.norm(actual-leading,2)<6*np.exp(-np.pi*g)


@pytest.mark.parametrize("p,r,t,g", [
    (2,1,(3,2,1),.11), (2,1,(3,2,1),.61),
    (2,2,(4,3,2,1),.06), (2,2,(4,3,2,1),.36),
    (3,1,(3,2,1,1,1),.29),
])
def test_monodromy_conditioning(p,r,t,g):
    v,proj,overlap=mm.second_frame(p,r,t)
    a=np.diag(r-p-v)
    b=(p+r)*proj
    s=2*np.pi*g
    change=mm.associator(g,a,b)
    compressed=overlap@change[:,:len(overlap)]
    sigma=np.linalg.svd(compressed,compute_uv=False)
    lower=1-np.expm1(s*(p+r-1))/np.expm1(s*(p+r))
    assert sigma[-1]**2>=lower-1.e-9
    if g<.2:
        weights=np.exp(s*np.diag(a)/2)
        positive=np.eye(len(v))+np.expm1(s*(p+r))*(change.conj().T@proj@change)
        positive*=np.outer(weights,weights)
        np.testing.assert_allclose(np.linalg.eigvalsh(positive),
                                   np.exp(s*np.linalg.eigvalsh(a+b)),atol=1.e-8)
