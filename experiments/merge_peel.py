"""Direct tests of the macroscopic first-row splitting identities."""
from itertools import combinations, permutations
from math import comb, factorial, prod, sqrt

import numpy as np

from . import square_recoupling as sr


def color_map(b, red, q, j):
    """Indicator of a prescribed split among the q distinguished slots."""
    sets = list(map(frozenset, combinations(range(b), red)))
    small = list(map(frozenset, combinations(range(b), q)))
    raw = np.array([[c & t == s for c in sets] for t in small
                    for s in map(frozenset, combinations(t, j))], float)
    incidence = np.array([[t <= c for c in sets] for t in small], float)
    prev = list(map(frozenset, combinations(range(b), q-1))) if q else []
    lower = np.array([[t <= c for c in sets] for t in prev], float)
    p = np.linalg.pinv(incidence) @ incidence
    if prev:
        p -= np.linalg.pinv(lower) @ lower
    normalized = incidence @ p/sqrt(comb(b-2*q, red-q))
    split = np.repeat(normalized, comb(q, j), axis=0)/sqrt(comb(q,j))
    signed = (-1)**(q-j)*sqrt(comb(q, j)*comb(b-2*q, red-q))
    return raw @ p, signed*split


def content(lam):
    return sum(j-i for i,r in enumerate(lam) for j in range(r))


def exchange(shape, group):
    n = sum(shape)
    mat = np.zeros((sr.dim(shape),)*2)
    for x,y in combinations(group, 2):
        perm = list(range(n))
        perm[x], perm[y] = y, x
        mat += sr.action((),shape,tuple(perm))
    return mat


def project(mat, eigenvalue):
    w,v = np.linalg.eigh(mat)
    v = v[:, np.isclose(w, eigenvalue)]
    return v @ v.T


def normalize(lam):
    return comb(sum(lam), lam[0])*sr.dim(lam[1:])/sr.dim(lam)


def overlap(shape, left, right):
    """Both sides of (3) in a fixed carrier, resolving each source mask."""
    n = sum(shape)
    a = shape[0]
    n1, n2 = sum(left), sum(right)
    assert n == n1+n2 and max(n1,n2) <= 4
    b = left[0]+right[0]
    q = b-a
    assert 0 <= q <= min(left[0], right[0])
    g1, g2 = range(n1), range(n1,n)
    joint = (project(exchange(shape,g1), content(left))
             @ project(exchange(shape,g2), content(right)))
    w,v = np.linalg.eigh(joint)
    v = v[:, w>.5]
    assert v.shape[1] > 0

    def sym(d):
        return project(exchange(shape,d), comb(len(d),2))

    cin = normalize(left)*normalize(right)
    cout = normalize(shape)
    lhs, rhs, gram = [np.zeros((v.shape[1],)*2) for _ in range(3)]
    for l in combinations(g1,left[0]):
        for r in combinations(g2,right[0]):
            d = l+r
            child = sym(l) @ sym(r) @ v
            selected = project(exchange(shape,d), content((a,q))) @ child
            gram += child.T @ child
            rhs += selected.T @ selected
            lhs += sum(v.T @ sym(k) @ selected for k in combinations(d,a))
    dim = comb(b,q)-(comb(b,q-1) if q else 0)
    return (gram/cin, lhs/sqrt(cin*cout),
            (comb(b,q)/dim)*sqrt(cin/cout)*rhs/cin, rhs/cin)


def free_erase(n, h):
    """Gram of the one-name erasure on injections of n-h names."""
    words = list(permutations(range(n), n-h))
    prev = np.zeros((len(words),)*2)
    for a in range(n-h):
        grams = np.array([[x[:a]+x[a+1:] == y[:a]+y[a+1:] for x in words]
                          for y in words], float)
        prev += grams
    return prev


def padding_scale(lam,gamma,u):
    """Single-axis squared overlap (11)."""
    k = sum(gamma)
    h = k-sum(lam)
    q = gamma[0]-h
    tail = gamma[1:]+(0,)*(len(lam)-len(gamma)+1)
    return (prod(u-j for j in range(q))
            /prod(u+h+1-j+i for i,r in enumerate(lam,1)
                  for j in range(tail[i-1]+1,r+1)))


def padded_carrier(lam, alpha, beta, u):
    """Column of both ordered-injection registers on the padded names."""
    from . import merge_angular as ma
    k, t = sum(alpha), sum(lam)
    n = k+u
    words = list(permutations(range(n),t))
    ids = {x:i for i,x in enumerate(words)}
    m = np.zeros((len(ids),len(ids)))
    v = ma.carrier(k,lam,alpha,beta)[:,0]
    for y,c in zip(ma.labels(k,t), v, strict=True):
        for order in permutations(y):
            m[ids[tuple(x for x,_ in order)],ids[tuple(z for _,z in order)]] = c/sqrt(factorial(t))
    p = project(free_erase(n,n-t),0)
    return words,p @ m @ p
