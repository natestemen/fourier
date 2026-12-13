"""Small, literal checks of the vectorized point-score encoder (no hidden oracle).

Independent constructions compare a basis-state isometry, physical coset states,
and a closed pullback formula. Enumeration is a verifier, not a quantum circuit.
"""

from fractions import Fraction
from itertools import permutations
from math import factorial, sqrt

import numpy as np
from scipy import sparse

from gi_pgm_probe import group_elements, hidden_involutions, multiply


def _logical(m):
    center = np.eye(m) - np.ones((m, m)) / m
    ps = tuple(permutations(range(m)))
    scores = np.array([(np.eye(m)[list(u)] - 1 / m).ravel() for u in ps])
    return ps, scores, np.kron(center, center)


def _involutions(m):
    if m < 2:
        return 1
    a, b = 1, 1
    for n in range(2, m + 1):
        a, b = b, b + (n - 1) * a
    return b


def score_masses(m, t):
    """Exact (herald, hit and herald) probabilities for 2t supplied copies."""
    if type(m) is not int or type(t) is not int or not 2 <= m <= 100 or not 1 <= t <= 1000:
        raise ValueError("exact scalar check requires m=2..100 and t=1..1000")
    n, r = factorial(m), m - 1
    d, q = 2 * n**2, 2**t - 1
    a, b, c = 3**t - 2**t, 4**t - 2 * 3**t + 2**t, 8**t - 3 * 4**t + 2 * 2**t
    common = Fraction(r, n * q * d**(2 * t))
    i_m = _involutions(m)
    total = a * n * m + b * i_m * r + c * r
    hit = (Fraction(2 * a * n * r, m)
           + b * ((m - 2) * _involutions(m - 1) + Fraction(i_m, m))
           + Fraction(c * r**2, m))
    return common * total, common * hit


class LiteralEncoder:
    """Build W from actual group basis pairs; never allocate a D²-by-D² matrix."""

    def __init__(self, m, t):
        if (type(m) is not int or type(t) is not int
                or (m, t) not in {(2, 1), (2, 2), (3, 1)}):
            raise ValueError("literal W supports (m,t)=(2,1),(2,2),(3,1)")
        self.m, self.t = m, t
        self.ps, self.scores, self.projector = _logical(m)
        xs = group_elements(m)
        index = {x: i for i, x in enumerate(xs)}
        n, self.d = len(self.ps), len(xs)
        self.D = self.d**t
        q = 2**t - 1
        points = np.arange(self.D)
        digits = np.array(np.unravel_index(points, [self.d] * t))
        self.w = np.zeros((self.D**2, m**2))
        self.states = []
        for a_u, h in zip(self.scores, hidden_involutions(m), strict=True):
            right = np.array([index[multiply(x, h)] for x in xs])
            for subset in range(1, q + 1):
                dest = tuple(right[x] if subset & (1 << k) else x for k, x in enumerate(digits))
                second = np.ravel_multi_index(dest, [self.d] * t)
                self.w[points * self.D + second] += a_u
            # An independent physical input: start with the one-copy density
            # matrix and take Kronecker products, not the mask expansion above.
            shift = sparse.csr_matrix((np.ones(self.d), (right, np.arange(self.d))),
                                      shape=(self.d, self.d))
            one = (sparse.eye(self.d, format="csr") + shift) / self.d
            state = one
            for _ in range(1, t):
                state = sparse.kron(state, one, format="csr")
            self.states.append(state)
        self.w *= sqrt((m - 1) / (n * q * self.D))

    def vectorized_scores(self):
        """Columns vec(T(P e_ij)), calculated from the independent density matrices."""
        return sum(state.toarray().reshape(-1, 1) * a
                   for a, state in zip(self.scores, self.states, strict=True)) / len(self.ps)

    def pullback(self, s):
        """W†(rho_s^t tensor rho_s^t)W, by left/right sparse matrix multiplication."""
        state = self.states[self.ps.index(tuple(s))]
        def act(col):
            mat = col.reshape(self.D, self.D)
            return (state @ (state @ mat).T).T.ravel()
        return self.w.T @ np.column_stack([act(col) for col in self.w.T])


def predicted_pullback(s, t):
    """Analytic logical matrix for arbitrary t via twisted swaps and fixed points."""
    m = len(s)
    if sorted(s) != list(range(m)) or not 2 <= m <= 6 or type(t) is not int or not 1 <= t <= 10:
        raise ValueError("small prediction requires a permutation of 2..6 points, t=1..10")
    ps, scores, p = _logical(m)
    si = tuple(s.index(i) for i in range(m))
    n, r = factorial(m), m - 1
    indices = np.array([si[j] * m + s[i] for i in range(m) for j in range(m)])
    swap = np.eye(m**2)[indices]
    fixed = [a for u, a in zip(ps, scores, strict=True)
             if all(si[u[si[u[i]]]] == i for i in range(m))]
    planted = scores[ps.index(tuple(s))]
    a, b, c = 3**t - 2**t, 4**t - 2 * 3**t + 2**t, 8**t - 3 * 4**t + 2 * 2**t
    return ((a * n / r) * (p @ (np.eye(m**2) + swap) @ p)
            + b * (np.array(fixed).T @ fixed) + c * np.outer(planted, planted)
            ) * r / (n * (2**t - 1) * (2 * n**2)**(2 * t))


def product_trace_pullback(s, t):
    """Finite m=2,3 reference without constructing multi-copy physical registers.

    Centering cancels identity-only subsets; the remaining traces of four
    likelihood operators factor across copies. Evaluate single-copy traces by
    sparse matrix multiplication without using the closed expression for them.
    """
    if not 2 <= len(s) <= 3 or type(t) is not int or not 1 <= t <= 10:
        raise ValueError("single-copy trace verifier requires m=2,3 and t=1..10")
    one = LiteralEncoder(len(s), 1)
    planted = one.states[one.ps.index(tuple(s))] * one.d
    words = [(state * one.d) @ planted for state in one.states]
    kernel = np.array([[(u @ v).diagonal().sum() / one.d for v in words] for u in words])
    n, r = len(words), len(s) - 1
    return (one.scores.T @ (kernel**t) @ one.scores) * r / (
        n * (2**t - 1) * one.d**(2 * t))


class LiteralSpectator:
    """Literal two-copy W' with retained x. Only sparse physical operators are formed."""

    def __init__(self, m):
        if type(m) is not int or m not in (2, 3):
            raise ValueError("literal spectator requires m=2,3")
        self.m = m
        self.ps, scores, self.projector = _logical(m)
        xs = group_elements(m)
        self.d, edges = len(xs), m**2
        pos = {x: i for i, x in enumerate(xs)}
        idx = np.arange(self.d)
        rows, cols, values, self.shifts = [], [], [], []
        for h, a in zip(hidden_involutions(m), scores, strict=True):
            dest = np.array([pos[multiply(x, h)] for x in xs])
            rows.extend(np.repeat(idx * self.d + dest, edges))
            cols.extend((idx[:, None]*edges + np.arange(edges)).ravel())
            values.extend(np.tile(a, self.d))
            self.shifts.append(sparse.csr_matrix((np.ones(self.d), (dest, idx)),
                                                 shape=(self.d, self.d)))
        self.w = sparse.csr_matrix((np.asarray(values) * sqrt((m-1)/len(scores)), (rows, cols)),
                                   shape=(self.d**2, self.d * edges))
        # A fixed, secret-independent class filter on x. Get its signed
        # projections by diagonalizing the actual regular class average.
        eig, vec = np.linalg.eigh(sum(self.shifts).toarray() / len(self.shifts))
        self.plus = vec[:, eig > 1e-10] @ vec[:, eig > 1e-10].T
        self.minus = vec[:, eig < -1e-10] @ vec[:, eig < -1e-10].T

    def pullback(self, s=None):
        """Actual W'† (rho tensor rho) W'; None denotes two maximally mixed inputs."""
        one = sparse.eye(self.d, format="csr")
        if s is not None:
            one = one + self.shifts[self.ps.index(tuple(s))]
        state = sparse.kron(one / self.d, one / self.d, format="csr")
        return (self.w.T @ state @ self.w).tocsr()

    def readout_law(self, pullback):
        """Physical sign/vertex readout, including the zero/failure random pair."""
        m = self.m
        plus, minus = np.zeros((m, m)), np.zeros((m, m))
        for e in range(m**2):
            coord = pullback[e::m**2, e::m**2].toarray()
            plus.flat[e] = np.vdot(self.plus, coord).real
            minus.flat[e] = np.vdot(self.minus, coord).real
        rerouted = (minus.sum(axis=1, keepdims=True) - minus) / (m-1)
        return plus + rerouted + (1 - plus.sum() - minus.sum()) / m**2


if __name__ == "__main__":
    for m, t in [(2, 2), (3, 1), (3, 2), (3, 3)]:
        herald, hit = score_masses(m, t)
        print(f"m={m}, copies={2*t}: herald={herald}, conditional hit={hit/herald}, "
              f"unconditional gain={hit - herald/m}")
