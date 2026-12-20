"""Small independent checks of the full ordered raising product on determinant inputs.

These routines track all nonzero colored words. They are only for small rectangles.
The circuit argument uses the spin frame given by the local carry instead.
"""
from itertools import combinations, permutations, product
from math import prod, sqrt

import numpy as np

from .mixed_spin import double_staircase
from .rectangle_spin import frame
from .square_frame import gram


def determinant(p, q, spin=0):
    """Product of q unnormalized p-color wedges and one spin basis vector."""
    cols = list(permutations(range(p)))
    signs = {col: (-1)**sum(a > b for a, b in combinations(col, 2)) for col in cols}
    return {(sum(words, ()), spin): prod(signs[w] for w in words)
            for words in product(cols, repeat=q)}


def move(vector, terms):
    """Each term gives a target word, one Majorana axis and a coefficient."""
    output = {}
    for (word, spin), value in vector.items():
        for target, j, coeff in terms(word):
            i = j//2
            sign = (-1)**(spin % (1 << i)).bit_count()
            phase = 1j*(-1)**((spin >> i) & 1) if j % 2 else 1
            key = target, spin ^ (1 << i)
            output[key] = output.get(key, 0) + sign*phase*coeff*value
    return {key: x for key, x in output.items() if abs(x) > 1e-11}


def odd(vector, a, b):
    return move(vector, lambda w: ((w[:j]+(a,)+w[j+1:], j, 1)
                                   for j, x in enumerate(w) if x == b))


def last(vector):
    return move(vector, lambda w: [(w, len(w)-1, 1)])


def shifted_jm(vector):
    """Last JM element times sqrt(2), with the difference lift."""
    def terms(w):
        for j in range(len(w)-1):
            other = w[:j]+w[-1:]+w[j+1:-1]+w[j:j+1]
            yield other, len(w)-1, 1
            yield other, j, -1
    return move(vector, terms)


def add(a, b, scale=1):
    out = dict(a)
    for key, x in b.items():
        out[key] = out.get(key, 0) + scale*x
    return {key: x for key, x in out.items() if abs(x) > 1e-10}


def norm2(a):
    return sum(abs(x)**2 for x in a.values())


def terminal_prediction(vector, p, q):
    """(2)–(4) in the original colors, using polynomial last-corner projectors."""
    beta = double_staircase(p, q)
    c = q-p
    chol = np.linalg.cholesky(frame(p, c) if c else gram(p))
    result = {}
    for row, length in enumerate(reversed(beta)):
        piece = vector
        h = length*(length-1)
        for other in beta:
            if other != length:
                k = other*(other-1)
                diff = add(shifted_jm(shifted_jm(piece)), piece, -k)
                piece = {key: x/(h-k) for key, x in diff.items()}
        if c:
            result = add(result, shifted_jm(piece), c/h)
        for i in range(p):
            result = add(result, odd(piece, i, i), chol[row, p-1-i]/sqrt(beta[i]))
    return result
