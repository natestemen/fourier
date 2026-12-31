"""Dense checks for collective physical determinant evolution at balance."""
from fractions import Fraction
from itertools import permutations
from math import factorial, prod, sqrt

import numpy as np

from . import merge_angular as ma
from . import merge_collective as mc
from . import merge_product as mp


def echo(k):
    """Average with collision parity on all words, retaining invalid rows."""
    words, valid, _ = mc.chart(k)
    sign = np.array([(-1)**(k-w.count(k)-len(set(w)-{k})) for w in words])
    return valid, tuple((g + sign[:, None]*g*sign)[:, valid]/2 for g in mc.parallel(k))


def moves(k, matchings):
    """Move to unused targets within a given list of source masks."""
    index = {x: i for i, x in enumerate(matchings)}
    result = np.zeros((len(index),)*2)
    for j, x in enumerate(matchings):
        for b in set(range(k))-{v for v, _ in x}:
            for pos, (_, i) in enumerate(x):
                y = tuple(sorted(x[:pos]+x[pos+1:]+((b, i),)))
                result[index[y], j] = 1/k
    return result


def vacuum(k, n, s):
    """Physical compression. Use one extra source and sum its k orthogonal copies."""
    before = ma.labels(k, n)
    after = [tuple(sorted(x+((b, k),))) for x in before
             for b in set(range(k))-{v for v, _ in x}]
    insert = np.repeat(np.eye(len(before)), k-n, axis=0)/sqrt(k)
    left, u = np.linalg.eigh(moves(k, after))
    right, v = np.linalg.eigh(moves(k, before))
    gaps = left[:, None]-right
    weighted = u @ ((u.T @ insert @ v)/np.maximum(1/k, 1+s*s*(gaps+2/k))) @ v.T
    return k*s*s*insert.T @ weighted


def strip_value(gamma, nu, s):
    k = sum(gamma)
    j = k-sum(nu)
    return k*(1-prod(1-s*s/(k+s*s*(j+1-c)) for c in mp.cells(gamma, nu)))


def strip_average(ts):
    """Both sides of (3) exactly for positive integer shifted contents."""
    m = len(ts)
    total = Fraction(0)
    for order in permutations(ts):
        weight = prod(1+Fraction(1, y-x)
                      for i, x in enumerate(order) for y in order[i+1:])
        total += weight*Fraction(1, prod((x+i)**2 for i, x in enumerate(order)))
    return total/factorial(m), Fraction(1, prod(x*(x+m-1) for x in ts))


def hermitian_powers(w, degree):
    """Extract every positive extreme coefficient from Hermitian Chebyshev series."""
    count = 2*degree+1
    result = np.zeros((degree, *w.shape), complex)
    for z in np.exp(2j*np.pi*np.arange(count)/count):
        r = (z*w+z.conjugate()*w.conj().T)/2
        prev, curr = np.eye(len(w)), r
        for m in range(1, degree+1):
            result[m-1] += (2*z**(-m)/count)*curr
            prev, curr = curr, 2*r@curr-prev
    return result


def physical_step(k, n, s):
    """Construct (4) on matching names using both blank compressions."""
    before, after = ma.labels(k, n), ma.labels(k, n-1)
    erase = np.array([[set(y).issubset(x) for x in before] for y in after])/sqrt(k)
    left, u = np.linalg.eigh(moves(k, after))
    right, v = np.linalg.eigh(moves(k, before))
    a = np.maximum(1/k, 1+s*s*(1/k-left[:, None]+right))
    weighted = u @ ((u.T @ erase @ v)*np.sqrt(1+s*s/(k*a))/a) @ v.T
    value = vacuum(k, n, s)
    rev = [before.index(tuple(sorted((i, b) for b, i in x))) for x in before]
    total = np.eye(len(before))
    for h in [value, value[np.ix_(rev, rev)]]:
        eig, vec = np.linalg.eigh(h)
        total = total @ (vec/np.sqrt(1-eig/k)) @ vec.T
    return weighted @ total/sqrt(1+s*s*(k-n+1)/k)


def physical_log(k, s):
    """Use both sets of additional sources and Hermitian extreme coefficients."""
    names = ma.rooks(k)
    ranks = [np.array([i for i, x in enumerate(names) if len(x) == n]) for n in range(k+1)]
    d = np.zeros((len(names),)*2)
    for n in range(1, k+1):
        d[np.ix_(ranks[n-1], ranks[n])] = physical_step(k, n, s)
    powers = hermitian_powers(d/k, k)
    h = sum((-1)**m*k*s**(3*m-3)/m*x.real for m, x in enumerate(powers, 1))
    return h-h.T


def compact_residual(k):
    """Independent residual via the exact normalized compact products and carrier lifts."""
    from . import merge_logarithm as ml, square_recoupling as sr
    names = ma.rooks(k)
    pairs = []
    for a in sr.shapes(k):
        for b in sr.shapes(k):
            shapes = mp.md.channels(a, b)
            if not shapes:
                continue
            lift = []
            for nu in shapes:
                ids = [i for i, x in enumerate(names) if len(x) == sum(nu)]
                carrier = ma.carrier(k, nu, a, b)
                block = np.zeros((len(names), carrier.shape[1]))
                block[ids] = carrier
                lift.append(block)
            pairs.append((a, b, shapes, np.hstack(lift), np.eye(lift[0].shape[1])))

    def residual(s):
        result = np.zeros((len(names),)*2)
        for a, b, shapes, lift, eye in pairs:
            exact, _, q = ml.split_generator(a, b, s)
            r = s*s/k
            scale = []
            for nu in shapes:
                j = k-sum(nu)
                scale.append(sqrt(prod(1+r*r/((1+r*(j-c))*(1+r*(j+2-c)))
                                       for c in mp.cells(nu, ()))))
            approx = exact/np.array(scale)
            for m in range(1, k+1):
                delta = (np.linalg.matrix_power(exact, m)-np.linalg.matrix_power(approx, m))
                q += (-1)**m*(s**3/k)**(m-1)/m*(delta-delta.T)
            result += lift @ np.kron(q, eye) @ lift.T
        return result
    return residual


def integrated(k):
    """Evolve the physical principal part and independent compact correction together."""
    from scipy.integrate import solve_ivp
    residual = compact_residual(k)
    n = len(ma.rooks(k))

    def rhs(s, data):
        p, v = data.reshape(2, n, n)
        return np.stack([p @ physical_log(k, s), v @ p @ residual(s) @ p.T]).ravel()

    initial = np.stack([np.eye(n)]*2)
    solution = solve_ivp(rhs, (0., 1.), initial.ravel(), method="DOP853",
                         atol=1e-13, rtol=1e-11)
    if not solution.success:
        raise RuntimeError(solution.message)
    p, v = solution.y[:, -1].reshape(2, n, n)
    return p, v @ p
