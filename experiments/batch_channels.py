"""Matrix-valued Cauchy identity for a skew window of b insertions.

For S contained in T let gamma=T/S, b=|gamma|+1.  The star ports carry
Ind_{S_(b-1)}^{S_b} V_gamma, with b choices for the star location.  The
other input ports are skew paths T/(S-x) and the outputs are (T+y)/S.
X and Y multiply these paths by the contents x and y of the extra boxes.

For the unitary [Phi C] emitted by the streaming window, telescoping the
content changes of an active letter along each collision path gives

    Y C - C X = Phi Psi,     C.T Y C = X.

Psi records beta-weighted incoming amplitudes immediately before every
collision. The factorization survives coincident x,y, whereas division
by y-x need not. In the star basis the resolvent obeys

    (Phi.T (z-Y)^(-1) Phi)^(-1) = (I-K_gamma(z)) / f_S(z).

K has zero diagonal time blocks. Its (0,1) block on a skew word d is
1/(z-content(d[0])). All other off-diagonal blocks follow by permutation
covariance. This file computes both sides independently using dense matrices.
The cost is not a quantum circuit bound.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from prefix_amortization_probe import corner_contents
from streaming_induction import STAR, Partition, add_row, reference_a
from window_ports import (
    Boundary, input_ports, output_ports, scatter, vertex_shape, vertices, wire,
)


def _content(shape, row):
    return (shape[row-1] if row <= len(shape) else 0) + 1 - row


def _word(shape, rows):
    contents = []
    for row in rows:
        contents.append(_content(shape, row))
        shape = add_row(shape, row)
    return tuple(contents)


def _generator(labels, i):
    """Young adjacent swap, or move a star without changing the skew word."""
    pos = {key: j for j, key in enumerate(labels)}
    if len(pos) != len(labels):
        raise AssertionError("duplicate skew path")
    matrix = np.zeros((len(labels), len(labels)))
    for j, (extra, word) in enumerate(labels):
        a, b = word[i:i+2]
        if a is None or b is None:
            diag = 0.0
        else:
            diag = 1.0 / (b-a)
        matrix[j, j] = diag
        if abs(diag) < 1:
            swapped = word[:i] + (b, a) + word[i+2:]
            matrix[pos[extra, swapped], j] = sqrt(1-diag**2)
    return matrix


@dataclass(frozen=True)
class Channels:
    base: Partition
    end: Partition
    stars: tuple
    incoming: tuple
    outgoing: tuple
    phi: np.ndarray
    c: np.ndarray
    psi: np.ndarray

    @property
    def x(self):
        return np.array([x for x, _ in self.incoming], dtype=float)

    @property
    def y(self):
        return np.array([y for y, _ in self.outgoing], dtype=float)

    @property
    def b(self):
        return sum(self.end) - sum(self.base) + 1

    def actions(self, i):
        if not 0 <= i < self.b - 1:
            raise ValueError("adjacent transposition outside the window")
        return tuple(_generator(labels, i) for labels in
                     (self.stars, self.incoming, self.outgoing))

    def kernel(self, z=None):
        """Return K_gamma(z), or the star corner Phi.T Y Phi if z is omitted."""
        return self._transport(lambda c: 1 if z is None else 1/(z-c))

    def channel_gram(self):
        """Independent formula for Psi Psi.T from gamma and |S|."""
        return sum(self.base)*np.eye(len(self.stars)) + self._transport(lambda c: c)

    def _transport(self, seed_weight):
        """Transport the (0,1) block along adjacent transpositions. An ordered
        pair (t,u) with t<u is reached by first moving 1 to u, then 0 to t.
        The other triangle uses transpose, including for complex z.
        """
        dim = len(self.stars)
        if self.b == 1:
            return np.zeros((dim, dim))
        q = dim // self.b
        weights = np.array([seed_weight(word[1]) for _, word in self.stars[:q]])
        result = np.zeros((dim, dim), dtype=np.result_type(float, weights))
        seed = np.zeros_like(result)
        seed[:q, q:2*q] = np.diag(weights)
        generators = [_generator(self.stars, i) for i in range(self.b-1)]
        for u in range(1, self.b):
            if u > 1:
                g = generators[u-1]
                seed = g @ seed @ g.T
            entry = seed
            for t in range(u):
                if t:
                    g = generators[t-1]
                    entry = g @ entry @ g.T
                result += entry + entry.T
        return result

    def inverse_resolvent(self, z):
        x, y = corner_contents(self.base)
        g = np.prod([z-a for a in x]) / np.prod([z-b for b in y])
        return g * (np.eye(len(self.stars)) - self.kernel(z))

    def displacement(self):
        return self.y[:, None]*self.c - self.c*self.x[None, :]

    def standard_projection(self, labels):
        """One row of the standard S3 isotype, retaining all multiplicities."""
        if self.b != 3:
            raise ValueError("standard projection is specific to S3")
        a, b = (_generator(labels, i) for i in range(2))
        eye = np.eye(len(labels))
        return ((2*eye - a @ b - b @ a) / 3) @ ((eye + a) / 2)


def _before_collisions(S, nodes, sources):
    """Forward amplitudes before a collision, independent of the exit map."""
    psi = np.zeros((len(nodes), len(sources)))
    for j, port in enumerate(sources):
        pending = {(port.v, port.row): 1.0}
        for i, v in enumerate(nodes):
            shape = vertex_shape(S, v)
            rows, cols, a = reference_a(shape)
            for k, r in enumerate(cols[1:], 1):
                weight = pending.get((v, r), 0.0)
                if not weight:
                    continue
                pole = shape[r-1] - r
                beta = 1 / sqrt(sum((a[h, 0]/(_content(shape, u)-pole))**2
                                    for h, u in enumerate(rows)))
                psi[i, j] += weight * beta
                for u, amplitude in zip(rows, a[:, k]):
                    dest = wire(v, u)
                    if dest is not None:
                        pending[dest] = pending.get(dest, 0.0) + weight*amplitude
    return psi


def channels(S: Partition, T: Partition) -> Channels:
    """Construct each external basis in signed content coordinates."""
    if len(S) > len(T) or any(a > b for a, b in zip(S, T)):
        raise ValueError("S must be contained in T")
    nodes = vertices(S, T)
    stars, incoming, outgoing = [], [], []
    starts, sources, exits = [], [], []
    for v in nodes:
        d = _word(S, v.w)
        left, right = d[:v.t], d[v.t:]
        for r in input_ports(S, v)[0]:
            port = Boundary(S, T, (), (), sum(T)+1, v, r, 1)
            if r == STAR:
                stars.append((None, left + (None,) + right))
                starts.append(port)
            else:
                x = S[r-1] - r
                incoming.append((x, left + (x,) + right))
                sources.append(port)
        for r in output_ports(S, v)[0]:
            y = _content(T, r)
            outgoing.append((y, left + (y,) + right))
            exits.append(Boundary(S, T, (), (), sum(T)+1, v, r, 1))
    rows = {port: i for i, port in enumerate(exits)}
    full = np.zeros((len(exits), len(starts) + len(sources)))
    for j, port in enumerate(starts + sources):
        for dest, value in scatter(port).items():
            full[rows[dest], j] = value.real
    return Channels(S, T, tuple(stars), tuple(incoming), tuple(outgoing),
                    full[:, :len(stars)], full[:, len(stars):],
                    _before_collisions(S, nodes, sources))
