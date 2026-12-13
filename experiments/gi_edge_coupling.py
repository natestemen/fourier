"""Finite reference for signed diagonal fusion after local Fourier failures.

Neither partition enumeration nor dense diagonalization is used by the
claimed circuit. They are independent ways to evaluate its small-size bias.
"""

from collections import Counter
from fractions import Fraction
from functools import cache
from math import factorial, prod

import numpy as np

from gi_antichain_signal import _algebra
from gi_phase_readout import instance


@cache
def _parts(n, ceiling):
    if n == 0:
        return ((),)
    return tuple((k,) + rest for k in range(min(n, ceiling), 0, -1)
                 for rest in _parts(n-k, k))


@cache
def _character(lam, cycle):
    """Murnaghan--Nakayama with literal skew-diagram connectivity tests."""
    if not cycle:
        return int(not lam)
    cells = {(i,j) for i,row in enumerate(lam) for j in range(row)}
    total = 0
    for small in _parts(sum(lam)-cycle[0], lam[0]):
        if len(small) > len(lam) or any(k > lam[i] for i,k in enumerate(small)):
            continue
        strip = cells - {(i,j) for i,row in enumerate(small) for j in range(row)}
        if any({(i+1,j), (i,j+1), (i+1,j+1)} <= strip for i,j in strip):
            continue
        seen = {next(iter(strip))}
        todo = list(seen)
        while todo:
            i,j = todo.pop()
            for nxt in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
                if nxt in strip and nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        if seen == strip:
            height = len({i for i,j in strip})-1
            total += (-1)**height * _character(small, cycle[1:])
    return total


def coupled_bias(m, copies):
    """Exact edge bias using the class sums, at original degree m."""
    if type(m) is not int or not 2 <= m <= 11 or type(copies) is not int or not 2 <= copies <= 64:
        raise ValueError("finite reference requires 2 <= m <= 11, 2 <= copies <= 64")
    n = m-1
    order = factorial(n)
    shapes = _parts(n,n)
    identity = (1,)*n
    dims = [_character(lam, identity) for lam in shapes]
    assert sum(d*d for d in dims) == order
    char = {a:[_character(lam, a) for lam in shapes] for a in shapes}
    size = {a:order//prod(k**v*factorial(v) for k,v in Counter(a).items()) for a in shapes}
    b = Fraction(sum(d**3 for d in dims), order**2)
    w = Fraction(sum(d**4 for d in dims), order**2)
    root = Fraction(0)
    for a in shapes:
        for c in shapes:
            cross = [x*y for x,y in zip(char[a], char[c])]
            q = (a == c == identity) - Fraction(sum(d*d*x for d,x in zip(dims,cross)), order**2)
            root += Fraction(size[a]*size[c]*sum(d*x for d,x in zip(dims,cross)),
                             order**2) * q**copies
    leaves = b*sum((1-w)**i for i in range(copies))
    return b, w, root, (leaves+root)/(2*m)


def schur_reference(n, copies, *, literal=False):
    """Apply the failure projection to actual states, then the common root sign.

    literal=True builds the full joint observable with all tensor indices.
    The alternative exactly contracts the diagonal right action term by term.
    """
    if type(n) is not int or not 1 <= n <= 3 or type(copies) is not int or not 2 <= copies <= 8:
        raise ValueError("finite dense input limits exceeded")
    d = 2*factorial(n)**2
    if literal and d**copies > 300:
        raise ValueError("literal joint matrix too large")
    _, right, _, coeff, _, tau, hidden = _algebra(n)
    units = [np.eye(d)[:, rows] for rows in right]
    one_b = sum(b*r for b,r in zip(coeff,units))
    q = np.eye(d)-one_b@one_b
    def tensor(power):
        acc = np.ones((1,1))
        for _ in range(copies):
            acc = np.kron(acc,power)
        return acc
    rmat = sum(b*tensor(x) for b,x in zip(coeff,units)) if literal else None
    results = []
    for rho in (tau, *hidden):
        leftover = q@rho@q
        root = (np.sum(rmat*tensor(leftover).T) if literal else
                sum(b*np.trace(unit@leftover)**copies for b,unit in zip(coeff,units)))
        leaves = np.trace(one_b@rho)*sum(np.trace(leftover)**i for i in range(copies))
        results.append((float(root), float(leaves+root)))
    return np.array(results)


def tree_bias(m, copies):
    """Exact balanced-tree reward and fail mass by character multiplication.

    Tables are for validation only. Each subtree stores the subnormalized
    diagonal base-group character of the space where all its tests failed.
    """
    if type(m) is not int or not 2 <= m <= 9 or type(copies) is not int or not 1 <= copies <= 32:
        raise ValueError("finite character tree requires 2 <= m <= 9 and 1 <= copies <= 32")
    n = m-1
    order = factorial(n)
    shapes = _parts(n,n)
    identity = (1,)*n
    dims = [_character(lam,identity) for lam in shapes]
    size = {a:order//prod(k**v*factorial(v) for k,v in Counter(a).items()) for a in shapes}
    chars = {(a,c):tuple(_character(lam,a)*_character(lam,c) for lam in shapes)
             for a in shapes for c in shapes}

    @cache
    def visit(t):
        if t == 1:
            pre = {pair:Fraction(pair == (identity,identity)) for pair in chars}
            earned = 0
        else:
            left, a = visit(t//2)
            right, b = visit(t-t//2)
            pre = {pair:left[pair]*right[pair] for pair in chars}
            earned = a+left[identity,identity]*b
        eq = [sum(size[a]*size[c]*pre[a,c]*chars[a,c][j] for a,c in chars)/order**2
              for j in range(len(shapes))]
        assert min(eq) >= 0
        after = {pair:pre[pair]-sum(x*y for x,y in zip(eq,chars[pair])) for pair in chars}
        return after, earned+sum(x*d for x,d in zip(eq,dims))

    failure, mean = visit(copies)
    return mean/(2*m), failure[identity,identity]


def crossing_means(m):
    """Exact matched-child means at masks 011 then 110, without conditioning."""
    if type(m) is not int or not 2 <= m <= 11:
        raise ValueError("finite character reference requires 2 <= m <= 11")
    n = m-1
    order = factorial(n)
    shapes = _parts(n,n)
    dims = [_character(lam,(1,)*n) for lam in shapes]
    b = Fraction(sum(x**3 for x in dims),order**2)
    w = Fraction(sum(x**4 for x in dims),order**2)
    kappa = Fraction()
    for a in shapes:
        size = order//prod(k**v*factorial(v) for k,v in Counter(a).items())
        p = Fraction(sum(x*x*_character(lam,a)**2 for x,lam in zip(dims,shapes)),order**2)
        kappa += size*p*p
    return b, w, kappa, b*(1-2*w+kappa)


def narrow_budget(m):
    """No mask enumeration: exact certified bound at the prescribed budget."""
    if type(m) is not int or not 5 <= m <= 128:
        raise ValueError("budget reference requires 5 <= m <= 128")
    order = factorial(m-1)
    r = order**2//16
    w = Fraction(2,order**2)
    mean = r*w*(Fraction(1,2)-2*(r-1)*w)
    return r, r.bit_length(), mean/(2*m)


def _narrow_coeff(n):
    """Group coefficients of the signed unit-eigenvalue filter at n=2,3."""
    if n not in (2,3):
        raise ValueError("finite narrow filter requires degree 2 or 3")
    group, _, _, _ = instance(n,1)
    def sign(a):
        return (-1)**sum(a[i] > a[j] for i in range(n) for j in range(i+1,n))
    return np.array([f*(1+sign(a)*sign(c))/factorial(n)**2 for a,c,f in group])


def narrow_spectrum(m):
    """Regular-matrix check: compare parity filter with the true unit spectrum."""
    _, right, _, _, _, _, hidden = _algebra(m-1)
    coeff = _narrow_coeff(m-1)
    d = len(coeff)
    ident = np.eye(d)
    projected = sum(c*ident[:,rows] for c,rows in zip(coeff,right))
    c = d*np.mean(hidden,axis=0)-ident
    ev,basis = np.linalg.eigh(c)
    unit = (basis*np.where(np.isclose(abs(ev),1),np.sign(ev),0))@basis.T
    return (np.max(abs(projected-unit)), np.linalg.norm(c-projected,2),
            np.trace(projected@projected)/d)


def crossing_contraction(m, *, narrow=False):
    """Independent actual three-copy word contraction, no joint matrix."""
    if type(m) is not int or not 2 <= m <= 4:
        raise ValueError("finite word contraction requires 2 <= m <= 4")
    e, _, mult, coeff, traces, _, _ = _algebra(m-1)
    if narrow:
        coeff = _narrow_coeff(m-1)
    # Products in the regular algebra directly from the diagonalized B.
    q = -np.bincount(mult.ravel(),weights=np.outer(coeff,coeff).ravel(),
                     minlength=len(coeff))
    q[e] += 1
    even = np.flatnonzero(abs(q) > 1e-12)
    odd = np.flatnonzero(abs(coeff) > 1e-12)
    u,l,v = even[:,None,None],odd[None,:,None],even[None,None,:]
    uv,ulv = mult[u,v],mult[mult[u,l],v]
    weights = q[u]*coeff[l]*q[v]
    return np.array([np.sum(weights*t[uv]*t[ulv]*t[l]) for t in traces])


def narrow_crossing_retained_mean(m):
    """Evaluate the *truncated source* contribution, not the physical source."""
    e, _, mult, _, _, _, _ = _algebra(m-1)
    b = _narrow_coeff(m-1)
    q = -np.bincount(mult.ravel(),weights=np.outer(b,b).ravel(),minlength=len(b))
    q[e] += 1
    # In the normalized trace of C'_110 Q'_011 B'_110 Q'_011, three
    # independent register traces enforce h=l^-1, v=u^-1, and hu=uh.
    # Both coefficient arrays are real and inversion-invariant.
    return sum(x*x*sum(q[mult[h] == mult[:,h]]**2) for h,x in enumerate(b))


def literal_masks(m, copies, mask_list):
    """Honest group-basis Lüders branch matrices, including the final fallback."""
    if (type(m) is not int or type(copies) is not int or not 2 <= m <= 4 or
            not 1 <= copies <= 4 or (2*factorial(m-1)**2)**copies > 512):
        raise ValueError("literal dimension must be <= 512")
    mask_list = tuple(mask_list)
    if (len(set(mask_list)) != len(mask_list) or
            any(type(k) is not int or not 0 < k < 1<<copies for k in mask_list)):
        raise ValueError("masks must be distinct nonempty subsets of the copies")
    _, right, _, coeff, _, tau, hidden = _algebra(m-1)
    d = len(tau)
    total = d**copies
    digits = np.array(np.unravel_index(np.arange(total),(d,)*copies))
    ident = np.eye(total)
    failure = ident.copy()
    score = np.zeros_like(ident)
    for mask in mask_list:
        b = np.zeros_like(ident)
        for v, rows in zip(coeff,right):
            out = digits.copy()
            for i in range(copies):
                if mask & (1<<i):
                    out[i] = rows[digits[i]]
            b[np.ravel_multi_index(out,(d,)*copies), np.arange(total)] += v
        score += failure.T @ b @ failure
        failure = (ident-b@b) @ failure
    def tensor(rho):
        x = np.array([[1.]])
        for _ in range(copies):
            x = np.kron(x,rho)
        return x
    return np.array([(np.sum(score*tensor(rho).T)/(2*m),
                      np.sum((failure.T@failure)*tensor(rho).T)) for rho in (tau,*hidden)])


def literal_tree(m, copies):
    """Select the balanced postorder masks for the literal circuit."""
    if type(copies) is not int or not 1 <= copies <= 4:
        raise ValueError("literal tree requires 1 <= copies <= 4")
    def masks(l,r):
        if r == l+1:
            return [1<<l]
        mid = (l+r)//2
        return masks(l,mid) + masks(mid,r) + [sum(1<<i for i in range(l,r))]
    return literal_masks(m,copies,masks(0,copies))
