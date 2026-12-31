"""Small exact-quadrature reference for the highest-weight flag transfer.

Dense tensor powers, finite angular quadratures and matrix roots are used
only for checking the identities. These routines do not price a circuit.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, factorial, pi, prod, sqrt

import numpy as np
from scipy.special import roots_jacobi


def givens(q, i, j, x, phase):
    """x is squared cosine. Labels i,j are zero based."""
    g = np.eye(q, dtype=complex)
    g[i, i] = g[j, j] = sqrt(x)
    g[j, i] = np.exp(1j*phase)*sqrt(1-x)
    g[i, j] = -np.conj(g[j, i])
    return g


def factor(g):
    """g^* = lower . diag . upper, returning diag and inverse upper."""
    h = g.conj().T
    q = len(h)
    n = np.eye(q, dtype=complex)
    d = []
    for i in range(q):
        if i:
            n[:i, i] = np.linalg.solve(h[:i, :i], -h[:i, i])
        d.append(h[i] @ n[:, i])
    return np.asarray(d), n


def border(u, r):
    """Add a fresh group at the right, keeping the previous flag frame."""
    p, q = len(u), len(r)
    shear = np.eye(q, dtype=complex)
    shear[:p, p:] = u @ r[:p, p:] @ np.linalg.inv(r[p:, p:])
    return shear


def moving(g):
    """Lower factor in the frame rotating with the processed bands."""
    d, n = factor(g)
    return d, g.conj().T @ n


def act(matrix, degree, cols):
    """Apply a tensor power to a collection of column vectors."""
    a = cols.reshape((len(matrix),)*degree + (-1,))
    for i in range(degree):
        a = np.moveaxis(np.tensordot(matrix, a, axes=(1, i)), 0, i)
    return a.reshape(cols.shape)


def dimension(theta):
    return round(prod(1+(theta[i]-theta[j])/(j-i)
                      for i, j in combinations(range(len(theta)), 2)))


def layer(theta, p, order=None, phases=None):
    """Cross a single new coordinate with the previous p, ordinary Haar law."""
    q = len(theta)
    width = theta[0]-theta[-1]
    order = order or (width+2)//2
    phases = phases or (2*width+1)
    grids = []
    for i in range(p):
        values, weights = roots_jacobi(order, 0, p-i-1)
        grids.append([(givens(q, i, p, (s+1)/2, 2*pi*r/phases), w/weights.sum()/phases)
                      for s, w in zip(values, weights) for r in range(phases)])
    for steps in product(*grids):
        g = np.eye(q, dtype=complex)
        for r, _ in steps:
            g = g @ r
        yield g, prod(weight for _, weight in steps)


def terminal(theta, t, projection, g):
    """The whole coefficient map in Haar measure, before orbit decoding."""
    d, n = factor(g)
    return sqrt(dimension(theta))*np.prod(d**theta)*act(n, t*len(theta), projection)


def stage(theta, p, g):
    """Finite single-coordinate insertion on the t=1 memory."""
    d, lower = moving(g)
    ratio = prod(1+(theta[i]-theta[p])/(p-i) for i in range(p))
    return sqrt(ratio)*np.prod(d**theta)*act(lower, len(theta), np.eye(len(theta)**len(theta)))


def fixed_steps(theta, projection):
    """A single fixed second step works at all values of the first angle."""
    assert len(theta) == 3
    first = [(g, sqrt(w)*stage(theta, 1, g) @ projection) for g, w in layer(theta, 1)]
    second = [(g, sqrt(w)*stage(theta, 2, g)) for g, w in layer(theta, 2)]
    # Compress to the reachable span before taking any matrix roots.
    u, s, _ = np.linalg.svd(np.hstack([y for _, y in first]), full_matrices=False)
    basis = u[:, s > 1.e-10]
    gram = sum((z @ basis).conj().T @ (z @ basis) for _, z in second)
    h, h_inv = root(gram), root(gram, True)
    e = [(g, h @ basis.conj().T @ y) for g, y in first]
    f = [(g, z @ basis @ h_inv) for g, z in second]
    return e, f


def root(h, inverse=False):
    eigen, basis = np.linalg.eigh((h+h.conj().T)/2)
    assert eigen.min() > 1.e-12
    return (basis*(eigen**(-.5 if inverse else .5))) @ basis.conj().T


def normalized_steps(theta, projection, order=None, phases=None):
    """Two exact conditional transfers for a three-coordinate chart at t=1."""
    assert len(theta) == 3
    second = list(layer(theta, 2, order, phases))
    for g1, p1 in layer(theta, 1, order, phases):
        leaves = [sqrt(p1*p2)*terminal(theta, 1, projection, g1 @ g2) for g2, p2 in second]
        h = sum(y.conj().T @ y for y in leaves)
        yield root(h), [y @ root(h, True) for y in leaves], leaves


def spin_row(d, u):
    """One normalized pair, starting on its weight-zero spin-u line."""
    if not 0 <= u <= d:
        raise ValueError("incompatible channel")
    return np.array([(-1)**r*sqrt(comb(d, u)*comb(u, r)*comb(u+r, r)
                                  / (comb(d+u+1, u)*comb(d, r)))
                     for r in range(u+1)])


def suffix_moment(theta, counts):
    """Exact last-column weight. Return None for a forbidden moment."""
    assert len(counts) == len(theta)-1 and theta[-2] > theta[-1]
    remaining = sum(counts)
    weight = Fraction(prod(factorial(r) for r in counts))
    for i, r in enumerate(counts):
        a = len(counts)-i+theta[i]-theta[-1]
        if remaining >= a:
            return None
        weight /= factorial(a-1)//factorial(a-1-remaining)
        if i:
            previous = len(counts)-i+1+theta[i-1]-theta[-1]
            weight *= factorial(previous)//factorial(previous-remaining)
        remaining -= r
    return weight


def one_letter_block(theta):
    """Success matrix for erasing the marked slot, on distinct singleton bands.

    Outputs are (count label, word). Each successful transfer records the
    label it created, with a minus sign. Indices here are zero based.
    """
    q = len(theta)
    assert all(x > y for x, y in zip(theta, theta[1:]))
    words = [x for x in product(range(q), repeat=q) if x.count(q-1) == 1]
    weights = [float(suffix_moment(theta, [int(i == j) for i in range(q-1)]))
               for j in range(q-1)]
    scale = sqrt(1+q*sum(weights))
    rows = {}
    for col, word in enumerate(words):
        slot = word.index(q-1)
        for label, amplitude in enumerate([1.]+[-sqrt(q*w) for w in weights]):
            out = list(word)
            if label:
                out[slot] = label-1
                amplitude /= sqrt(q)
            key = label, tuple(out)
            rows.setdefault(key, np.zeros(len(words)))[col] = amplitude/scale
    return words, list(rows), np.array(list(rows.values())), scale
