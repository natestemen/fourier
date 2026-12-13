"""Verify a full coordinate permutation and the measurement of actual coset states."""

from fractions import Fraction
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from gi_phase_readout import _inv, _mul, _perminv, instance


class Pairs:
    def __init__(self,m):
        self.m = m
        self.group, _, self.null, self.hidden = instance(m,1)
        self.ps = tuple(permutations(range(m)))
        self.d, self.n = len(self.group), len(self.ps)
        d,n = self.d,self.n
        idx = {x:i for i,x in enumerate(self.group)}
        pi = {p:i for i,p in enumerate(self.ps)}
        self.coords = np.full((d,n,n,2),-1)
        self.absolute = np.full((d,d),-1)
        self.bits = np.zeros(d**2,dtype=int)
        for i,x in enumerate(self.group):
            xi = _inv(x)
            for j,z in enumerate(self.group):
                eta = _mul(z,xi)
                v,g,c = eta
                hu = _mul(_mul(xi,(v,_perminv(v),1)),x)
                u = hu[0]
                assert hu == (u,_perminv(u),1)
                self.coords[i,pi[u],pi[g],c] = i*d+j
                self.absolute[i,idx[eta]] = i*d+j
                self.bits[i*d+j] = c
                # Inverse chart, independent of the old second register.
                newv = _mul(_mul(x,(u,_perminv(u),1)),xi)[0]
                assert _mul((newv,g,c),x) == z
        assert np.array_equal(np.sort(self.coords.ravel()),np.arange(d*d))
        assert np.array_equal(np.sort(self.absolute.ravel()),np.arange(d*d))
        # Score embedding and class sign, each built at one register only.
        score = np.array([(np.eye(m)[list(u)]-1/m).ravel() for u in self.ps])
        self.w = sparse.kron(sparse.eye(d),score*np.sqrt((m-1)/n),format="csr")
        vals,vecs = np.linalg.eigh(d*np.mean(self.hidden,axis=0)-np.eye(d))
        self.plus = vecs[:,vals>1e-10]@vecs[:,vals>1e-10].T
        self.minus = vecs[:,vals< -1e-10]@vecs[:,vals< -1e-10].T

    def state(self,one):
        # Form the actual two-copy state, then erase exactly the physical
        # matrix entries that straddle the two measured flip outcomes.
        two = sparse.kron(sparse.csr_matrix(one),sparse.csr_matrix(one),format="coo")
        keep = self.bits[two.row] == self.bits[two.col]
        return sparse.csr_matrix((two.data[keep],(two.row[keep],two.col[keep])),shape=two.shape)

    def encoded_law(self,state):
        m,d,n = self.m,self.d,self.n
        accumulated = sparse.csr_matrix((d*m*m,d*m*m))
        for g in range(n):
            for c in (0,1):
                rows = self.coords[:,:,g,c].ravel()
                physical = state[rows,:][:,rows]
                accumulated += self.w.T@physical@self.w
        plus,minus = np.zeros((m,m)),np.zeros((m,m))
        for e in range(m*m):
            xmat = accumulated[e::m*m,e::m*m].toarray()
            plus.flat[e] = np.vdot(self.plus,xmat).real
            minus.flat[e] = np.vdot(self.minus,xmat).real
        neg = (minus.sum(axis=1,keepdims=True)-minus)/(m-1)
        law = plus+neg+(1-plus.sum()-minus.sum())/m**2
        return accumulated.diagonal().sum(),law


@pytest.fixture(scope="module",params=[2,3])
def chart(request):
    return Pairs(request.param)


def test_complete_chart_and_physical_one_copy_equivalence(chart):
    d = chart.d
    order = chart.absolute.ravel()
    for one in (chart.null,*chart.hidden):
        actual = chart.state(one)[order,:][:,order]
        required = sparse.kron(sparse.csr_matrix(one),sparse.eye(d)/d,format="csr")
        assert sparse.linalg.norm(actual-required) < 1e-14


def test_logical_action_with_all_spectators(chart):
    m = chart.m
    for s,one in zip(chart.ps,chart.hidden,strict=True):
        state = chart.state(one)
        # The shift on x is read directly from the numeric one-copy state.
        xshift = sparse.csr_matrix(chart.d*one-np.eye(chart.d))
        twist = [chart.ps.index(tuple(s[_perminv(u)[s[i]]] for i in range(m))) for u in chart.ps]
        ushift = sparse.csr_matrix((np.ones(chart.n),(twist,np.arange(chart.n))))
        sim = sparse.kron(sparse.kron(xshift,ushift),sparse.eye(2*chart.n),format="csr")
        expected = (sparse.eye(chart.d**2,format="csr")+sim)/chart.d**2
        physical = chart.coords.ravel()
        assert sparse.linalg.norm(state[physical,:][:,physical]-expected) < 1e-14


def test_all_fibers_score_the_supplied_inputs(chart):
    m = chart.m
    for s,one in ((None,chart.null),*zip(chart.ps,chart.hidden,strict=True)):
        flag,law = chart.encoded_law(chart.state(one))
        assert flag == pytest.approx((m-1)**2/chart.n,abs=2e-14)
        assert np.min(law) >= 0 and law.sum() == pytest.approx(1)
        if s is None:
            np.testing.assert_allclose(law,1/m**2,atol=1e-14,rtol=0)
        else:
            gain = 0 if m == 2 else Fraction(5,216)
            assert sum(law[i,j] for i,j in enumerate(s)) == pytest.approx(1/m+float(gain),abs=2e-14)
