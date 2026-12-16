"""Whole signed open rectangles by two boundary frames and a crossed 9j.

All spaces here are dense small examples. The recoupling calculation uses
only skew Young generators and binary restriction maps. A separate reference
sweeps the grid for comparison. See docs/qft/recoupling/square-recoupling.md.
"""
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import factorial, prod, sqrt
from typing import NamedTuple

import numpy as np
from fourier.diagrams import partitions

if __package__:
    from .fused_frontier import _initial, _step, schedules
    from .panel_swap import _chain_basis
    from .pieri_stream import contains
    from .strip_exchange import _paths
else:
    from fused_frontier import _initial, _step, schedules
    from panel_swap import _chain_basis
    from pieri_stream import contains
    from strip_exchange import _paths


@lru_cache(maxsize=1024)
def shapes(n):
    return tuple(tuple(x) for x in partitions(n)) if n >= 0 else ()


@lru_cache(maxsize=2048)
def words(base, end):
    if not contains(end, base):
        return ()
    return tuple(w for w, _ in _paths(base, end))


def dim(lam):
    return len(words((), lam))


@lru_cache(maxsize=1024)
def density(lam):
    return Fraction(dim(lam), factorial(sum(lam)))


@lru_cache(maxsize=1024)
def generators(base, end):
    paths = _paths(base, end)
    pos = {word: j for j, (word, _) in enumerate(paths)}
    ops = []
    for i in range(sum(end)-sum(base)-1):
        u = np.zeros((len(paths), len(paths)))
        for j, (w, c) in enumerate(paths):
            a = 1/(c[i+1]-c[i])
            u[j, j] = a
            if abs(a) < 1:
                v = w[:i]+(w[i+1], w[i])+w[i+2:]
                u[pos[v], j] = sqrt(1-a*a)
        ops.append(u)
    return tuple(ops)


@lru_cache(maxsize=4096)
def action(base, end, perm):
    """Zero-based destination list on the skew labels."""
    if tuple(sorted(perm)) != tuple(range(sum(end)-sum(base))):
        raise ValueError("permutation length and skew interval must agree")
    ops = generators(base, end)
    u = np.eye(len(words(base, end)))
    data = list(perm)
    for i in range(len(data)):
        j = data.index(i)
        while j > i:
            data[j-1], data[j] = data[j], data[j-1]
            u = ops[j-1] @ u
            j -= 1
    return u


@lru_cache(maxsize=8192)
def subduction(mu, nu, lam):
    """Each matrix is one isometry [nu] -> [lam/mu] in a common real gauge.

    Resolve the first tableau's joint Jucys--Murphy eigenvalue, then
    transport its entire multiplicity space along adjacent swaps.
    """
    if sum(mu)+sum(nu) != sum(lam) or not contains(lam, mu):
        return ()
    n = len(words(mu, lam))
    ops = generators(mu, lam)
    canonical = _paths((), nu)[0][1]
    jm = np.zeros((n, n))
    loss = jm.copy()
    for g, c in zip(ops, canonical[1:], strict=True):
        jm = g @ jm @ g + g
        defect = jm-c*np.eye(n)
        loss += defect.T @ defect
    eigenvalues, vecs = np.linalg.eigh(loss)
    sub = vecs[:, eigenvalues < 1e-8]
    if not sub.shape[1]:
        return ()
    # Deterministic orthonormal frame within a degenerate eigenspace.
    frame = []
    for v in sub @ sub.T:
        for w in frame:
            v = v - np.dot(v, w)*w
        if np.linalg.norm(v) > 1e-8:
            frame.append(v/np.linalg.norm(v))
        if len(frame) == sub.shape[1]:
            break
    columns = {0: np.stack(frame, axis=1)}
    todo = deque([0])
    small = generators((), nu)
    while todo:
        i = todo.popleft()
        for g, s in zip(ops, small, strict=True):
            for j in np.flatnonzero(s[:, i]):
                if j not in columns:
                    columns[j] = (g @ columns[i] - s[i, i]*columns[i])/s[j, i]
                    todo.append(j)
    return tuple(np.stack([columns[i][:, p] for i in range(dim(nu))], axis=1)
                 for p in range(len(frame)))


class Input(NamedTuple):
    kappa: tuple
    xi: tuple
    eta: tuple
    omega: tuple
    u: int
    v: int
    p: int
    q: int


class Output(NamedTuple):
    t: tuple
    x: int
    y: int


def channels(r, s, alpha, beta):
    """R and S are the southwest and northeast partitions."""
    h, k = sum(alpha), sum(beta)
    if sum(s)+h != sum(r)+k:
        raise ValueError("inconsistent external sizes")
    inputs, outputs = [], []
    for z in range(min(h, k)+1):
        for kap in shapes(sum(r)-h+z):
            for xi in shapes(h-z):
                for eta, omega in product(shapes(k-z), shapes(z)):
                    maps = (subduction(kap, xi, r), subduction(kap, eta, s),
                            subduction(xi, omega, alpha), subduction(eta, omega, beta))
                    inputs.extend(Input(kap, xi, eta, omega, *indices)
                                  for indices in product(*(range(len(m)) for m in maps)))
    for t in shapes(sum(s)+h):
        outputs.extend(Output(t, x, y)
                       for x in range(len(subduction(s, alpha, t)))
                       for y in range(len(subduction(r, beta, t))))
    assert len(inputs) == len(outputs)
    return tuple(inputs), tuple(outputs)


@lru_cache(maxsize=4096)
def _cat(base, mid, end):
    idx = {w: i for i, w in enumerate(words(base, end))}
    return np.array([idx[a+b] for a in words(base, mid) for b in words(mid, end)])


def _pair(base, mid, end, x, y):
    v = np.zeros(len(words(base, end)))
    v[_cat(base, mid, end)] = np.kron(x, y)
    return v


def factor_squared(r, s, alpha, beta, inp, out):
    return (density(out.t)*prod(density(t) for t in inp[:4])
            / prod(density(t) for t in (r, s, alpha, beta)))


def projection_success(side):
    """Squared ordinary 9j overlap for the forced rectangular example."""
    if side < 1:
        raise ValueError("need a positive square side")
    return prod(1 - Fraction(side**2, (side+j-i)**2)
                for i in range(side) for j in range(side, 2*side))


def overlap(r, s, alpha, beta, inp, out, indices=(0, 0, 0)):
    """Ordinary four-leaf recoupling entry. No growth cells or hit shuffles."""
    kap, xi, eta, omega, u, v, p, q = inp
    t, x, y = out
    i, j, l = indices
    a, c, z = map(sum, (xi, eta, omega))
    f = subduction(kap, xi, r)[u][:, i]
    g = subduction(kap, eta, s)[v][:, j]
    def paired(nu, carrier, copy, index):
        data = np.zeros(dim(carrier))
        idx = _cat((), nu, carrier).reshape(dim(nu), -1)[index]
        data[idx] = subduction(nu, omega, carrier)[copy][:, l]
        return data
    xp = subduction(s, alpha, t)[x] @ paired(xi, alpha, p, i)
    yq = subduction(r, beta, t)[y] @ paired(eta, beta, q, j)
    row = _pair(kap, r, t, f, yq)
    col = _pair(kap, s, t, g, xp)
    swap = tuple(range(c, c+a))+tuple(range(c))+tuple(range(a+c, a+c+z))
    return col @ action(kap, t, swap) @ row


@lru_cache(maxsize=1024)
def kernel(r, s, alpha, beta, *, rescale=True):
    inputs, outputs = channels(r, s, alpha, beta)
    mat = np.zeros((len(outputs), len(inputs)))
    for i, out in enumerate(outputs):
        for j, inp in enumerate(inputs):
            d = sqrt(factor_squared(r, s, alpha, beta, inp, out)) if rescale else 1.
            mat[i, j] = d * overlap(r, s, alpha, beta, inp, out)
    return inputs, outputs, mat


@lru_cache(maxsize=4096)
def _signed(base, end, lengths, sign):
    labels, matrix = _chain_basis(base, end, tuple((h, sign) for h in lengths))
    return dict(zip(labels, matrix.T, strict=True))


def _placements(v, h, mask):
    """Send old letters to the first slots, hits to their partner-sorted slots."""
    pairs = [(i, j) for i in range(len(v)) for j in range(len(h))
             if mask >> (i*len(h)+j) & 1]

    def axis(lengths, side):
        old, slots, totals = [], {}, []
        offset = 0
        for i, length in enumerate(lengths):
            hits = sorted(p for p in pairs if p[side] == i)
            count = length-len(hits)
            totals.append(count)
            old.extend(range(offset, offset+count))
            for j, p in enumerate(hits):
                slots[p] = offset+count+j
            offset += length
        return tuple(totals), tuple(old+[slots[p] for p in pairs])

    return axis(v, 0), axis(h, 1)


def _input_frame(r, s, v, h, label, alpha, beta, left, right, inputs):
    path, mask = label
    kap = path[len(v)]
    (a, g), (c, f) = _placements(v, h, mask)
    z = mask.bit_count()
    u = _signed(kap, r, a, -1)[path[:len(v)][::-1]]
    w = _signed(kap, s, c, 1)[path[len(v)+1:]]
    l = action((), alpha, g).T @ left
    b = action((), beta, f).T @ right
    orbit = prod(factorial(j) for j in v+h) // prod(factorial(j) for j in a+c)
    index = factorial(sum(v))*factorial(sum(h)) // (
        factorial(sum(a))*factorial(sum(c))*factorial(z))
    values = np.zeros(len(inputs))
    for i, (k, xi, eta, om, x, y, p, q) in enumerate(inputs):
        if kap != k:
            continue
        left_mat = l[_cat((), xi, alpha)].reshape(dim(xi), -1) @ subduction(xi, om, alpha)[p]
        right_mat = b[_cat((), eta, beta)].reshape(dim(eta), -1) @ subduction(eta, om, beta)[q]
        # Apply the LR restriction to the suffix separately for each prefix.
        xmap = subduction(k, xi, r)[x].T @ u
        ymap = subduction(k, eta, s)[y].T @ w
        values[i] = sqrt(orbit*dim(alpha)*dim(beta)/(index*dim(xi)*dim(eta)*dim(om))) * (
            (xmap @ left_mat) @ (ymap @ right_mat))
    return values


def _output_frame(r, s, v, h, label, left, right, alpha, beta, outputs):
    path, mask = label
    assert not mask
    t = path[len(h)]
    u = _signed(s, t, v, -1)[path[len(h):-1][::-1]]
    w = _signed(r, t, h, 1)[path[1:len(h)+1]]
    return np.array([float((u @ subduction(s, alpha, t)[x] @ left) *
                           (w @ subduction(r, beta, t)[y] @ right)) if t == end else 0.
                     for end, x, y in outputs])


class Frames(NamedTuple):
    incoming: np.ndarray
    central: np.ndarray
    outgoing: np.ndarray
    blocks: tuple

    def matrix(self):
        return self.outgoing @ self.central @ self.incoming.T


def frames(r, s, v, h, start, finish):
    """Build all signed frames directly, using only endpoint labels."""
    incoming, outgoing, blocks = [], [], []
    n = len(start)
    central = np.zeros((n, n))
    for alpha, beta in product(shapes(sum(v)), shapes(sum(h))):
        vs, hs = _signed((), alpha, v, -1), _signed((), beta, h, 1)
        if not vs or not hs:
            continue
        inputs, outputs, block = kernel(r, s, alpha, beta)
        if not inputs:
            continue
        for left, right in product(vs.values(), hs.values()):
            a = len(incoming)
            central[a:a+len(block), a:a+len(block)] = block
            blocks.append((alpha, beta, len(block)))
            incoming.extend(np.array([_input_frame(r, s, v, h, label, alpha, beta,
                                                   left, right, inputs) for label in start]).T)
            outgoing.extend(np.array([_output_frame(r, s, v, h, label, left, right, alpha, beta,
                                                    outputs) for label in finish]).T)
    assert len(incoming) == len(outgoing) == n
    return Frames(np.array(incoming).T, central, np.array(outgoing).T, tuple(blocks))


def sweep(r, s, v, h):
    """Independently compute the dense signed sweep for the same basis ordering."""
    start = tuple(sorted(_initial(v, h, r, s, True)))
    old = start
    u = np.eye(len(start))
    for i, j in schedules(len(v), len(h))[0]:
        old, mat = _step(old, len(v)-i+j, 1 << (i*len(h)+j), True, v[i])
        u = mat @ u
    return start, old, u


def check(r, s, v, h):
    start, finish, expected = sweep(r, s, v, h)
    result = frames(r, s, v, h, start, finish)
    errors = [np.linalg.norm(m.T @ m-np.eye(len(m)), ord=np.inf)
              for m in result[:3]]
    return len(start), max((b[2] for b in result.blocks), default=0), max(errors), float(
        np.max(np.abs(result.matrix()-expected)))


if __name__ == "__main__":
    for args in [((), (), (1, 1, 1), (1, 1, 1)), ((2, 1), (2, 1), (1, 1), (1, 1)),
                 ((2, 1), (2, 1), (2, 1), (1, 2)), ((2, 1), (2, 1), (1, 1, 1), (1, 1, 1))]:
        print(args, check(*args))
