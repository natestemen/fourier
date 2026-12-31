"""Two-column tests of the whole balanced hit count, in physical word slots."""
from math import comb, sqrt

import numpy as np

from .ferrers_hits import sign, transpose, visible, words
from .streaming_induction import tableaux, young_transversal


def copies(sites, length):
    """Multiplicity of spin length/2 in a block of qubits."""
    if not 0 <= length <= sites or (sites-length) % 2:
        return 0
    k = (sites-length)//2
    return comb(sites, k) - (comb(sites, k-1) if k else 0)


def active_lines(length):
    """Highest lines in Sym^L times Sym^(L+1), ordered by first-cut count."""
    a = np.arange(length+1)
    source = (-1.)**a * np.sqrt(length+1-a)
    source /= np.linalg.norm(source)
    raised = np.zeros_like(source)
    raised[1:] = source[:-1] * np.sqrt(a[1:]*(length+1-a[1:]))
    scale = np.linalg.norm(raised)
    return source, raised/scale, scale


def column_line(m, cut, length, target=False):
    """A stable signed word with fixed singlet pairs in the inactive slots."""
    rank = (m-length)//2
    if length <= 0 or len(cut) != m or 2*rank != m-length or rank < 0:
        raise ValueError("Invalid cut or active length")
    outside = [i for i in range(2*m+1) if i not in cut]
    hist = (m+1+target, m-target)
    basis = words(hist)
    line = active_lines(length)[int(target)]
    result = np.zeros(len(basis))
    for k, w in enumerate(basis):
        phase = sign(w)
        for sites in (cut, outside):
            for i in range(0, 2*rank, 2):
                phase *= w[sites[i+1]]-w[sites[i]]
        if phase:
            a = sum(w[i] == 0 for i in cut[2*rank:])
            b = length+1+target-a
            if b <= length+1:
                result[k] = (phase * line[a] / 2**rank
                             / sqrt(comb(length, a)*comb(length+1, b)))
    shape = transpose(hist)
    return shape, result


def tableau_transfer(m, cut):
    """Sum over slots of changing the last box with a common tableau prefix."""
    source, target = transpose((m+1, m)), transpose((m+2, m-1))
    last = np.array([[float(p[:-1] == q[:-1]) for p in tableaux(source)]
                     for q in tableaux(target)])
    n = 2*m+1
    return sum(young_transversal(target, n, i+1) @ last
               @ young_transversal(source, n, i+1).T for i in cut)


def hybrid_line(m, length, target=False):
    """Display on alternating values and word on initial positions."""
    sh, left = column_line(m, range(1, 2*m+1, 2), m, target)
    _, right = column_line(m, range(m), length, target)
    return sh, visible(sh, column=True).T @ left, right


def spin_embedding(n, r, ones):
    """Ordinary qubit Schur embedding, ordered by binary word then spin path."""
    shape = (n-r, r) if r else (n,)
    paths = tableaux(shape)
    basis = words((ones, n-ones))
    result = np.ones((len(basis), len(paths)))
    for a, word in enumerate(basis):
        for b, p in enumerate(paths):
            j = z = 0
            for color, row in zip(word, p):
                weights = ((j+z+1, j-z), (j-z+1, j+z))[color]
                numerator = weights[row-1]
                if numerator == 0:
                    result[a, b] = 0.
                    break
                phase = -1 if color == 0 and row == 2 else 1
                result[a, b] *= phase*sqrt(numerator/(2*j+1))
                j += .5 if row == 1 else -.5
                z += .5 if color == 0 else -.5
    return result


def subset_sector(m):
    """Signed subset isometry built from spin paths, without Fourier matrices."""
    from .ferrers_hits import hybrid_records

    n = 2*m+1
    cut = tuple(1-u % 2 for u in range(n))
    row = words((m, m+1)).index(cut)
    records = hybrid_records(n)
    out = np.zeros((len(records), comb(n, m)))
    for r in range(m+1):
        nu = (n-r, r) if r else (n,)
        shape = transpose(nu)
        paths = tableaux(nu)
        weight = spin_embedding(n, r, m)
        highest = spin_embedding(n, r, n-r)
        display = np.zeros(len(paths))
        for i, p in enumerate(paths):
            transposed = tuple(p[:k+1].count(a) for k, a in enumerate(p))
            display[tableaux(shape).index(transposed)] = sign(p)*weight[row, i]
        display *= sqrt(comb(n, m)/len(paths))
        parity = np.array([sign(x) for x in words(nu)])
        word = parity[:, None]*(highest @ weight.T)
        use = [sh == shape for sh, _, _ in records]
        out[use] = np.kron(display[:, None], word)
    return out
