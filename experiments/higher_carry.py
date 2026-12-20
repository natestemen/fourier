"""Local Gram calculation for docs/qft/spin/higher-carry.md.

This small-height numerical reference works entirely with lowering words.
It never enumerates tableaux or tensors of size exponential in the area.
Shapes have a fixed length p, including trailing zeros. Indices start at zero.
"""
from functools import cache
from itertools import combinations, product
from math import sqrt

import numpy as np


def increment(shape, i, delta=1):
    return shape[:i] + (shape[i] + delta,) + shape[i+1:]


def partition(shape, strict=False):
    return min(shape) >= 0 and all(
        x >= y and not (strict and x == y > 0) for x, y in zip(shape, shape[1:])
    )


def roots(p, odd):
    return tuple((odd, b, a) for a, b in combinations(range(p), 2))


def before(weight, op):
    _, b, a = op
    return increment(increment(weight, b, -1), a)


def subsets(top, weight):
    odd = roots(len(top), 1)
    for n in range(len(odd)+1):
        for subset in combinations(odd, n):
            w = weight
            for op in subset:
                w = before(w, op)
            if w == top:
                yield subset


def adjoint(word):
    return tuple((kind, b, a) for kind, a, b in reversed(word))


def bracket(left, right):
    """The short terms in the supercommutator, with signs."""
    p, a, b = left
    q, c, d = right
    if b == c:
        yield 1, (p ^ q, a, d)
    if d == a:
        yield (1 if p and q else -1), (p ^ q, c, b)


def combine(columns, coefficients):
    """Right matrix multiplication of a block row of formal spin columns."""
    if not columns:
        return {}
    result = {}
    for col, block in zip(columns, np.vsplit(coefficients, len(columns)), strict=True):
        for key, mat in col.items():
            result[key] = result.get(key, 0) + mat @ block
    return result


def inverse_power(gram, exponent):
    eig, vec = np.linalg.eigh((gram + gram.conj().T)/2)
    keep = eig > 1e-10 * max(1, max(eig))
    if min(eig) < -1e-8 * max(1, max(eig)):
        raise ArithmeticError("negative eigenvalue of a Gram matrix")
    return (vec[:, keep] * eig[keep]**exponent) @ vec[:, keep].conj().T


class Local:
    """A fixed old shifted shape, its diagonal axes and the fresh axis.

    Each column maps the spin into the test tensor. A dictionary key (c,w)
    represents old lowering word w followed by color c, or c=None before
    appending a color. Its coefficient multiplies on the right.
    """

    def __init__(self, shape, diagonal, fresh):
        self.top = shape
        self.diagonal = tuple(diagonal)
        self.z = fresh
        self.eye = np.eye(len(fresh), dtype=complex)
        self.zero = self.eye * 0
        self.p = len(shape)
        self.ops = roots(self.p, 0) + roots(self.p, 1)
        self.expect = cache(self._expect)
        self.words = cache(self._words)
        self.projector = cache(self._projector)
        self.highest = cache(self._highest)
        self.carry = cache(self._carry)

    def _expect(self, word):
        """Highest frame expectation via the three supercommutators."""
        if not word:
            return self.eye
        if word[0][1] > word[0][2] or word[-1][1] < word[-1][2]:
            return self.zero
        for i, (left, right) in enumerate(zip(word, word[1:])):
            if np.sign(left[1]-left[2]) >= np.sign(right[1]-right[2]):
                continue
            prefix, suffix = word[:i], word[i+2:]
            sign = -1 if left[0] and right[0] else 1
            value = sign * self.expect(prefix + (right, left) + suffix)
            for coeff, op in bracket(left, right):
                value = value + coeff * self.expect(prefix + (op,) + suffix)
            return value
        value = self.eye
        for odd, a, b in word:
            assert a == b
            if not self.top[a]:
                return self.zero
            if odd:
                value = sqrt(self.top[a]) * value @ self.diagonal[a]
            else:
                value = self.top[a] * value
        return value

    def _words(self, weight, start=0):
        """Ordered old PBW words for this weight, including null columns."""
        if weight == self.top:
            return ((),)
        if min(weight) < 0 or any(np.cumsum(np.subtract(weight, self.top)) > 0):
            return ()
        return tuple(
            (self.ops[i],) + word
            for i in range(start, len(self.ops))
            for word in self.words(before(weight, self.ops[i]), i + self.ops[i][0])
        )

    def lower(self, column, op):
        odd, b, a = op
        result = {}
        for (color, word), mat in column.items():
            key = (color, (op,) + word)
            result[key] = result.get(key, 0) + mat
            if color == a:
                sign = (-1)**sum(r[0] for r in word)
                block = sign * self.z @ mat if odd else mat
                result[b, word] = result.get((b, word), 0) + block
        return result

    def inner(self, left, right):
        value = self.zero
        for (c, v), a in left.items():
            for (d, w), b in right.items():
                if c == d:
                    value = value + a.conj().T @ self.expect(adjoint(v)+w) @ b
        return value

    def gram(self, left, right):
        return np.block([[self.inner(x, y) for y in right] for x in left])

    def _projector(self, weight, mode):
        """Span to remove and inverse Gram for ordinary or joint highest."""
        if mode == 'old':
            cols = [{(None, w): self.eye} for w in self.words(weight)
                    if w and not w[0][0]]
        else:
            cols = []
            for odd, i in product(range(2 if mode == 'joint' else 1), range(self.p-1)):
                op = (odd, i+1, i)
                higher = before(weight, op)
                for c in range(self.p):
                    for w in self.words(increment(higher, c, -1)):
                        cols.append(self.lower({(c, w): self.eye}, op))
        return cols, inverse_power(self.gram(cols, cols), -1) if cols else None

    def project(self, column, weight, mode):
        cols, inv = self.projector(weight, mode)
        if not cols:
            return column
        coeff = -inv @ self.gram(cols, [column])
        return combine([column, *cols], np.vstack([self.eye, coeff]))

    def polar(self, columns):
        if not columns:
            return []
        factor = inverse_power(self.gram(columns, columns), -0.5)
        return [combine(columns, block) for block in np.hsplit(factor, len(columns))]

    def _highest(self, t):
        x = self.top[t]
        rotor = self.eye
        if x:
            cosine = sqrt(x/(x+1))
            rotor = ((1+cosine)*self.eye + self.z @ self.diagonal[t]/sqrt(x+1))
            rotor /= sqrt(2+2*cosine)
        raw = self.project({(t, ()): rotor}, increment(self.top, t), 'joint')
        return self.polar([raw])[0]

    def _carry(self, weight, t=None):
        top = self.top if t is None else increment(self.top, t)
        labels = tuple(subsets(top, weight))
        if not labels:
            return {}
        frame = {(None, ()): self.eye} if t is None else self.highest(t)
        cols = []
        for subset in labels:
            col = frame
            for op in reversed(subset):
                col = self.lower(col, op)
            if len(subset) % 2:
                col = combine([col], self.diagonal[0])
            cols.append(self.project(col, weight, 'old' if t is None else 'new'))
        return dict(zip(labels, self.polar(cols), strict=True))

    def step(self, mu):
        """Return incoming labels, outgoing labels, U and both legal projectors."""
        left, right = {}, {}
        for j in range(self.p):
            old = increment(mu, j, -1)
            if partition(old):
                cols = self.carry(old)
                raised = [self.project({(j, w): a for (_, w), a in col.items()}, mu, 'new')
                          for col in cols.values()]
                for subset, col in zip(cols, self.polar(raised), strict=True):
                    left[j, subset] = col
            if partition(increment(self.top, j), strict=True):
                for subset, col in self.carry(mu, j).items():
                    right[j, subset] = col
        if not left and not right:
            return (), (), *[np.zeros((0, 0), complex) for _ in range(3)]
        a, b = list(left.values()), list(right.values())
        if not a:
            u = np.zeros((len(b)*len(self.eye), 0), complex)
            return (), tuple(right), u, u.conj().T @ u, self.gram(b, b)
        if not b:
            u = np.zeros((0, len(a)*len(self.eye)), complex)
            return tuple(left), (), u, self.gram(a, a), u @ u.conj().T
        return tuple(left), tuple(right), self.gram(b, a), self.gram(a, a), self.gram(b, b)
