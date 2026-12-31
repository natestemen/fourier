"""Independent finite matrices for the collective signed-word transfer.

Use two names of each sign. Build the physical inner product from (2),
then compute a time integral exactly by spectral decomposition.
"""

from itertools import combinations
from math import sqrt

import numpy as np


def symmetric_units(degree, shift):
    """U(2) matrix units for a determinant times a symmetric power."""
    units = np.zeros((2, 2, degree + 1, degree + 1))
    for k in range(degree + 1):
        units[0, 0, k, k] = shift + k
        units[1, 1, k, k] = shift + degree - k
        if k < degree:
            units[0, 1, k+1, k] = units[1, 0, k, k+1] = sqrt((k+1)*(degree-k))
    return units


def exterior_creators():
    levels = [list(combinations(range(4), r)) for r in range(5)]
    c = [None]
    for r in range(1, 5):
        mats = np.zeros((4, len(levels[r]), len(levels[r-1])))
        for i, s in enumerate(levels[r]):
            for k, u in enumerate(s):
                mats[u, i, levels[r-1].index(s[:k]+s[k+1:])] = (-1)**k
        c.append(mats)
    return c


def raising(arm_pos, arm_neg, shift=32):
    """Orthogonal coordinates for all five degrees above the even component.

    The top has weights (shift+2+arm_pos, shift+2) and
    (shift+arm_neg, shift). Coordinates before orthogonalization are
    ordered monomials in the four lowering operators times a top vector.
    """
    plus = symmetric_units(arm_pos, shift+2)
    minus = symmetric_units(arm_neg, shift)
    size = (arm_pos+1)*(arm_neg+1)
    even = np.zeros((4, 4, size, size))
    for u in range(4):
        i, a = divmod(u, 2)
        for v in range(4):
            j, b = divmod(v, 2)
            if a == b:
                even[u, v] += np.kron(plus[i, j], np.eye(arm_neg+1))
            if i == j:
                even[u, v] += np.kron(np.eye(arm_pos+1), minus[b, a])
    base = even.copy()
    c = exterior_creators()
    gram = np.eye(size)
    result = [None]
    for r in range(1, 5):
        # Move R through the first creator of each ordered monomial.
        cols = []
        for s in combinations(range(4), r):
            v = s[0]
            rest = list(combinations(range(4), r-1)).index(s[1:])
            sl = slice(rest*size, (rest+1)*size)
            col = even[:, v, :, sl].copy()
            if r > 1:
                col -= np.kron(c[r-1][v], np.eye(size)) @ raw[:, :, sl]
            cols.append(col)
        raw = np.concatenate(cols, axis=2)
        # Recover the Gram matrix from the adjoint of each first creator.
        rows = []
        for s in combinations(range(4), r):
            idx = list(combinations(range(4), r-1)).index(s[1:])
            rows.append(gram[idx*size:(idx+1)*size, :] @ raw[s[0]])
        next_gram = np.vstack(rows)
        np.testing.assert_allclose(next_gram, next_gram.T, atol=1e-9)
        left = np.linalg.cholesky(gram).T
        right = np.linalg.cholesky(next_gram).T
        result.append(left @ raw @ np.linalg.inv(right))
        gram = next_gram
        if r == 4:
            break
        # A creator transforms as dual positive times defining negative.
        even = np.kron(np.eye(len(cols)), base)
        for u in range(4):
            i, a = divmod(u, 2)
            for v in range(4):
                j, b = divmod(v, 2)
                if a == b:
                    for x in range(2):
                        even[u, v] -= np.kron(c[r][2*j+x] @ c[r][2*i+x].T, np.eye(size))
                if i == j:
                    for x in range(2):
                        even[u, v] += np.kron(c[r][2*x+b] @ c[r][2*x+a].T, np.eye(size))
    return result


def normalized_spectrum(ops, r):
    """Form D on degree r-1 independently using the anticommutators."""
    dim = ops[r].shape[2]
    stacked = np.vstack(ops[r])
    matrix = stacked @ stacked.T
    if r > 1:
        lo = ops[r-1]
        matrix += np.block([[lo[j].T @ lo[i] for j in range(4)] for i in range(4)])
    k = stacked.T @ np.linalg.solve(matrix, stacked)
    assert k.shape == (dim, dim)
    return np.linalg.eigvalsh(k)/r


def fraction_spectrum(ops, r, shift=32):
    """All eigenvalues of the mean transfer fraction, bath initially empty."""
    c = exterior_creators()
    # Sector k has word degree r-k and bath degree k. A common sign
    # of all links between two sectors can be absorbed in their phases.
    links = []
    for k in range(r):
        link = sum(np.kron(c[k+1][u], ops[r-k][u]) for u in range(4))
        links.append(link)
    sizes = [links[0].shape[1]] + [link.shape[0] for link in links]
    blocks = np.cumsum([0] + sizes)
    h = np.zeros((sum(sizes),)*2)
    for k, link in enumerate(links):
        h[blocks[k+1]:blocks[k+2], blocks[k]:blocks[k+1]] = link
    eigen, vecs = np.linalg.eigh(h + h.T)
    obs = np.repeat(np.arange(r+1), sizes) / r
    freq = (eigen[:, None]-eigen[None, :]) * (4/sqrt(shift))
    kernel = np.exp(1j*freq) * np.sinc(freq/np.pi)
    average = kernel * (vecs.T @ (obs[:, None] * vecs))
    first = vecs[:sizes[0]]
    return np.linalg.eigvalsh(first @ average @ first.T)


if __name__ == "__main__":
    for arms in [(0, 0), (2, 1), (24, 0)]:
        ops = raising(*arms)
        for degree in range(1, 5):
            print(arms, degree, normalized_spectrum(ops, degree)[[0, -1]],
                  fraction_spectrum(ops, degree)[[0, -1]])
