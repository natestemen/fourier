"""Dense physical checks for the source sweep and its interaction picture."""
from math import ceil, prod, sqrt

import numpy as np
from scipy.linalg import expm

from .frame_algebraic import rooks


def batch_maps(k, batch):
    """Return C, R and S.  Words contain (target, source) pairs."""
    names = rooks(k)
    idx = {word: i for i, word in enumerate(names)}
    r = np.zeros((k*len(names), len(names)))
    s = np.zeros_like(r)
    c = np.zeros((len(names), len(names)))
    for col, word in enumerate(names):
        for target, source in word:
            if source in batch:
                row = idx[tuple(e for e in word if e != (target, source))]
                r[k*row+target, col] = 1
                s[k*row+source, col] = 1
                c[col, row] = 1/sqrt(k)
    return c, r, s


def generators(k, partition):
    mats = [batch_maps(k, batch)[0] for batch in partition]
    return [c-c.T for c in mats]


def sweep(gens, t, repetitions):
    out = np.eye(len(gens[0]))
    for gen in gens:
        out = out @ expm(t/repetitions*gen)
    return np.linalg.matrix_power(out, repetitions)


def weights(sizes):
    return [prod(r/(r-s) for s in sizes if s != r) for r in sizes]


def cubic_sizes(m):
    radius = 32*m**4*(1+(m-1).bit_length())
    return [ceil(radius/i**3) for i in range(1, m+1)]


def extrapolated(gens, t, sizes):
    return sum(c*sweep(gens, t, r) for c, r in zip(weights(sizes), sizes, strict=True))


def series(gens, repetitions, degree):
    """Taylor coefficients of exp(-tY) V(t/r)^r by matrix series multiplication."""
    eye = np.eye(len(gens[0]))
    out = [eye]+[np.zeros_like(eye) for _ in range(degree)]
    for g in [-sum(gens)]+[x/repetitions for x in gens]*repetitions:
        terms = [eye]
        for j in range(1, degree+1):
            terms.append((terms[-1] @ g)/j)
        out = [sum(out[j-i] @ terms[i] for i in range(j+1)) for j in range(degree+1)]
    return out


def _slot_spectrum(k, words, slots, axis):
    """Sum of the JM spectral projectors over an ordered alphabet.

    For local slots use the occupied axis in increasing order at fixed masks.
    For full slots permute all labels, including those missing.
    """
    from .frame_algebraic import swap
    ids = {x: i for i, x in enumerate(words)}
    counts = np.zeros((2*k+1, len(words), len(words)))
    for j in range(slots):
        op = np.zeros((len(words), len(words)))
        for col, word in enumerate(words):
            alphabet = range(k) if slots == k else sorted(e[axis] for e in word)
            for i in range(j):
                op[ids[swap(word, axis, alphabet[i], alphabet[j])], col] += 1
        eig, vec = np.linalg.eigh(op)
        for value in set(np.rint(eig).astype(int)):
            columns = vec[:, np.isclose(eig, value)]
            counts[k+value] += columns @ columns.T
    return counts


def physical_connection(k, gens):
    """Evaluate the product connection from swaps without any Young labels."""
    names = rooks(k)
    holes = np.array([k-len(x) for x in names])
    y = sum(gens)
    deletion = np.maximum(-y, 0.)
    blocks = []
    for j in range(k+1):
        ids = np.flatnonzero(holes == j)
        words = [names[i] for i in ids]
        occupied = _slot_spectrum(k, words, k-j, 0)
        target = _slot_spectrum(k, words, k, 0)
        source = _slot_spectrum(k, words, k, 1)
        contents = np.arange(-k, k+1).clip(1-k, k-1)
        x = np.einsum('i,ijk->jk', contents, target-occupied)
        x -= j*(j-1)/2*np.eye(len(ids))
        eig, vec = np.linalg.eigh(x/k)
        blocks.append((ids, target+source, occupied, eig, vec))

    def generator(s):
        r = s*s/k
        records = []
        for j in range(k):
            cols, full, occ, before, v = blocks[j]
            rows, _, _, after, u = blocks[j+1]
            log0 = np.log1p(r/(1+r*(j-contents)))
            log1 = np.log1p(r/(1+r*(j+1-contents)))
            h = (np.einsum('i,ijk->jk', log0, full)
                 - np.einsum('i,ijk->jk', log0+log1, occ)
                 - np.log1p(r*(j+1))*np.eye(len(cols)))/2
            e = u.T @ deletion[np.ix_(rows, cols)] @ expm(h) @ v
            diff = after[:, None]-before[None, :]
            # Outside the support of E the denominators need no evaluation.
            diff = np.where(abs(e) < 1e-13, 0., diff)
            first = 1+s*s*(1/k-diff)
            records.append((first, e*np.sqrt(1+r/first)))
        result = np.zeros_like(y)
        for m in range(1, k+1):
            power = np.eye(len(names))
            for step in range(m):
                op = np.zeros_like(y)
                for j in range(step, k):
                    cols, _, _, _, v = blocks[j]
                    rows, _, _, _, u = blocks[j+1]
                    f, coeff = records[j]
                    op[np.ix_(rows, cols)] = u @ (
                        coeff*f/((f-step*r)*(f+(m-step-1)*r))) @ v.T
                power = op @ power
            result += (-1)**m*(s**3/k)**(m-1)/m*power
        return result-result.T
    return generator


def evolve(k, partition, sizes=(1, 2, 4, 8, 16, 32, 64, 128)):
    """Integrate the residual with extrapolated sweeps in physical coordinates."""
    from scipy.integrate import solve_ivp
    gens = generators(k, partition)
    y = sum(gens)
    generator = physical_connection(k, gens)

    def rhs(s, data):
        v = data.reshape(y.shape)
        rotation = extrapolated(gens, s, sizes)
        return (v @ rotation @ (generator(s)-y) @ rotation.T).ravel()

    solved = solve_ivp(rhs, (0., 1.), np.eye(len(y)).ravel(), method="DOP853",
                       rtol=5e-11, atol=5e-13)
    if not solved.success:
        raise RuntimeError(solved.message)
    return solved.y[:, -1].reshape(y.shape) @ extrapolated(gens, 1., sizes)
