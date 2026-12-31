"""Scattering of the hypergeometric birth and death chain and its exterior powers."""
from itertools import combinations
from functools import lru_cache
from math import exp, expm1, fsum, log

from mpmath import mp

import numpy as np
from scipy.special import loggamma
from .frame_geometric import radial
from .hahn_circuit import Lattice, hahn_matrix


def one_body(m, r, s):
    """Symmetric chain in the normalized hit basis, shifted to top eigenvalue 0."""
    lat = Lattice(r, s, m-s, m-r)
    x = np.arange(lat.n+1) + lat.shift
    up = (r-x)*(s-x)
    down = x*(m-r-s+x)
    edge = np.diag(np.sqrt(up[:-1]*down[1:]), 1)
    return x, edge+edge.T-np.diag(up+down)


def phase(m, r, s, y, g):
    """Large-g connection amplitude to the ordinary Hahn channel of degree y."""
    x = min(r,s)-y
    h = loggamma(1+1j*g*np.arange(m+2)).imag
    f = np.cumsum(h)
    angle = (2*f[m-2*y] + h[m-2*y+1] - f[m-y+1] - f[y]
             - sum(f[k-y] for k in (r,m-r,s,m-s))
             + sum(f[k] for k in (x,r-x,s-x,m-r-s+x)))
    return (-1)**y*np.exp(1j*angle)


def crystal(m,r,s,g):
    hahn = hahn_matrix(Lattice(r,s,m-s,m-r))
    phases = [phase(m,r,s,y,g) for y in range(len(hahn))]
    return (hahn.T*np.array(phases))[:,::-1]


def connection(m,r,s,g):
    x, chain = one_body(m,r,s)
    return radial(x,g*chain,high=max(72., 6*g*m*m),order=24,end=-29.)


def q_hahn(m,r,s,g):
    """Hecke double-coset transform from a small binary Pieri stream."""
    from .pieri_stream import stream_column
    from .streaming_induction import tableau_contents
    t = -np.pi*g
    v = min(r,s)
    n = min(r,s,m-r,m-s)
    matrix = np.zeros((n+1,n+1))
    norm = np.zeros(n+1)
    for b in combinations(range(1,m+1), m-r):
        k = n-v+s-sum(j<=s for j in b)
        # The Hecke weight is q to the distance from the increasing mask in this fiber.
        lo = sum(j<=s for j in b)
        inv = sum(s-i for i in b if i<=s) - lo*(lo-1)//2
        inv += sum(m-i for i in b if i>s) - (m-r-lo)*(m-r-lo-1)//2
        c = np.exp(t*inv)
        norm[k] += c*c
        for (mu,word),a in stream_column((1,)*r,b,1,t).items():
            if 2 in word[:s] or abs(a)<1.e-15:
                continue
            y = m-mu[0]
            if y > n:  # The second horizontal strip cannot reach this shape.
                continue
            cells = tableau_contents(word)[s:]
            z = np.prod([np.sinh(t*(d-e+1))/np.sinh(t*(d-e))
                         for j,d in enumerate(cells) for e in cells[:j]])
            z /= np.prod([np.sinh(t*j)/np.sinh(t) for j in range(1,m-s+1)])
            matrix[y,k] += c*a*np.sqrt(z)
    return matrix / np.sqrt(norm)


def strip_log(start, runs, fact):
    """Log of a positive strip amplitude by telescoping products of q-numbers."""
    runs = [(t,n) for t,n in runs if n]
    lengths = list(start)
    value = -fact(sum(n for t,n in runs))
    intervals = []
    for t,n in runs:
        u = lengths[t]-t
        v = u+n-1
        lengths[t] += n
        value += fact(n)
        for a,b in intervals:
            if b < u:
                value += fact(v-a+1)-fact(u-a)-fact(v-b)+fact(u-b-1)
            else:
                assert v < a-1
                value += fact(a-u-1)-fact(a-v-2)-fact(b-u)+fact(b-v-1)
        intervals.append((u,v))
    return value/2


def entry(m, r, s, y, x, g, width=None):
    """One entry by a sum over intermediate second-row lengths only."""
    lam = np.pi*g

    @lru_cache(None)
    def prefix(n):
        return fsum(log(-expm1(-2*lam*i)) for i in range(1,n+1))

    return _sum_entry(m,r,s,y,x,lam,width,prefix,exp,fsum)


def band_entry(m, r, s, y, x, g, bits=70):
    """Evaluate one sparse entry at large m using only a log-product prefix."""
    if min(m, r, m-r, s, m-s, y, x, r-x, s-x, m-r-s+x) < 0:
        raise ValueError("invalid parameters")
    if y > min(r, s, m-r, m-s) or g <= 0 or bits < 1:
        raise ValueError("invalid channel, coupling or precision")
    with mp.workprec(bits + 96 + 3*m.bit_length() + int(12/g)):
        lam = mp.pi*g
        log_c = mp.pi**2/(12*lam)
        log_gap = mp.log(-mp.expm1(-lam))
        width = int(mp.ceil(((bits+4)*mp.log(2)+3*log_c-2*log_gap)/lam))
        if abs(y-(min(r,s)-x)) > width:
            return mp.mpf(0)
        limit = int(mp.ceil((mp.prec*mp.log(2)-2*log_gap)/(2*lam)))
        data = [mp.mpf(0)]
        for j in range(1,min(m+1,limit)+1):
            data.append(data[-1] + mp.log(-mp.expm1(-2*lam*j)))

        def prefix(n):
            assert n >= 0
            return data[min(n,len(data)-1)]

        return _sum_entry(m,r,s,y,x,lam,width,prefix,mp.exp,mp.fsum)


def _sum_entry(m,r,s,y,x,lam,width,prefix,exponential,total):
    b,k,e = s-x, r-x, m-r-s+x
    base = min(k,b)
    width = m if width is None else width

    def hp(i, n, step=1):
        if step == -1:
            i -= n-1
        return prefix(i+n-1)-prefix(i-1)

    def fact(n):
        assert n >= 0
        return lam*(n*(n-1))/2 - n*prefix(1) + prefix(n)

    def choose(n,t):
        return hp(n-t+1,t)-hp(1,t)

    log_scale = (choose(s,x)+choose(m-s,k))/2
    terms = []
    for h in range(max(0,y-e,base-width,y-width),min(y,base)+1):
        d = y-h
        # Sorted mask A^x B^b A^k B^e, output 1^s 2^h 1^(k-h) 2^d 1^(e-d).
        log_abs = -lam*((k-h)*(b-h)+d*(b-h+1))
        twice = hp(1,b)-hp(x+1,b)
        twice += hp(b,h,-1)-hp(s+1,h,-1)
        twice += hp(x+1,k-h)-hp(s+1-h,k-h)
        twice += hp(r-h,d,-1)-hp(s+k-2*h+1,d,-1)
        twice += hp(b-h+1,e-d)-hp(s+k-2*h+1-d,e-d)
        first = [(1,h),(0,k-h)]
        last = [(1,d),(0,e-d)]
        log_abs += (twice/2 + log_scale + strip_log((s,0),first+last,fact)
                    - 2*strip_log((s,0),first,fact)
                    - 2*strip_log((s+k-h,h),last,fact))
        terms.append((-1)**h*exponential(log_abs))
    return total(terms)


def compressed(m,r,s,g,width=None):
    hit, _ = one_body(m,r,s)
    return np.array([[entry(m,r,s,y,int(x),g,width) for x in hit]
                     for y in range(len(hit))])


def formula(m,r,s,g):
    hahn = hahn_matrix(Lattice(r,s,m-s,m-r))
    h = loggamma(1+1j*g*np.arange(m+2)).imag
    f = np.cumsum(h)
    y = np.arange(len(hahn))
    output = (2*f[m-2*y] + h[m-2*y+1] - f[m-y+1] - f[y]
              - sum(f[k-y] for k in (r,m-r,s,m-s)))
    x = min(r,s)-y[::-1]
    incoming = sum(f[k] for k in (x,r-x,s-x,m-r-s+x))
    return (hahn.T*np.exp(1j*output)) @ compressed(m,r,s,g)*np.exp(1j*incoming)


def wedge(u, p):
    """Ordered exterior power in increasing subset labels."""
    sets = list(combinations(range(len(u)), p))
    return np.asarray([[np.linalg.det(u[np.ix_(a,b)]) for b in sets] for a in sets])


def rectangle_data(r,s,a,b,p,q):
    """Independent diagonal data from the parent partition content formula."""
    assert r+b == s+a and q >= p and (q == p or r == s)
    m = r+b+p+q-2
    first, second = r+p-1,s+q-1
    hahn = hahn_matrix(Lattice(first,second,m-second,m-first))
    k = wedge(hahn,p)
    shift = max(0,r-a)
    sets = list(combinations(range(len(hahn)),p))
    hits, energies = [],[]
    for key in sets:
        delta = [j-i for i,j in enumerate(key)]
        outer = [r+b-z for z in delta] + [b]*(q-p) + delta[::-1]
        energies.append(sum(w*(w+1)//2-i*w for i,w in enumerate(outer,1)))
        hits.append(sum(key)+p*shift-p*(p-1)//2)
    center = k.T @ np.diag(energies) @ k
    return np.array(hits), center, (m,first,second)
