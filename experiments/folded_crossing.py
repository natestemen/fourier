"""Numerical checks for the low-rank time-cut construction.

Explicit x and y arrays, dense QR, and an SVD are used as independent
small-instance references. The circuit argument in docs/qft/induction/time-cuts.md uses
moments, disjoint rectangle sums and oblivious amplification instead.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, comb, pi, sin

import numpy as np


@dataclass(frozen=True)
class Frame:
    basis: np.ndarray
    leaves: tuple[tuple[int, int], ...]  # (first grid point, length)
    slots: tuple[slice, ...]


def fold(x, alpha, marks, degree, origin, width):
    """Orthogonal weighted monomials on occupied leaves only."""
    x, alpha = np.asarray(x), np.asarray(alpha)
    marks = tuple(marks)
    if degree < 0 or width <= 0 or width & (width - 1):
        raise ValueError("need nonnegative degree and power-of-two width")
    if not np.all((origin <= x) & (x < origin + width)):
        raise ValueError("grid misses a row")
    leaves, slots, columns = [], [], []

    def visit(lo, size):
        mask = (lo <= x) & (x < lo + size)
        if not mask.any():
            return
        if size > 1 and any(lo - 4*size < c < lo + size - 1 + 4*size for c in marks):
            visit(lo, size // 2)
            visit(lo + size // 2, size // 2)
            return
        t = (2*(x[mask] - lo) - (size - 1)) / size
        rank = min(degree + 1, len(t))
        h = alpha[mask, None] * np.vander(t, rank, increasing=True)
        q, r = np.linalg.qr(h)
        q *= np.sign(np.diag(r))
        block = np.zeros((len(x), rank))
        block[mask] = q
        leaves.append((lo, size))
        slots.append(slice(len(columns), len(columns) + rank))
        columns.extend(block.T)

    visit(origin, width)
    return Frame(np.array(columns).T, tuple(leaves), tuple(slots))


@dataclass(frozen=True)
class Crossing:
    frame: Frame
    exact: np.ndarray
    compressed: np.ndarray
    largest_mass_ratio: float
    terms_bound: int

    def expanded(self):
        return self.frame.basis @ self.compressed

    def amplified_isometry(self):
        """Full singular two-plane action in a canonical failure basis."""
        u, s, vh = np.linalg.svd(self.compressed, full_matrices=False)
        rounds = ceil(pi * self.terms_bound / 4)
        angle = pi / (4*rounds + 2)
        phases = (2*rounds + 1) * np.arcsin(s * sin(angle))
        return (self.frame.basis @ (u * np.sin(phases)) @ vh,
                np.cos(phases)[:, None] * vh)

    def amplified(self):
        top, failure = self.amplified_isometry()
        return top, np.linalg.norm(failure, 2)


def crossing(x, alpha, y, degree, marks=None):
    """Build the first-separated dyadic expansion for selected columns y.

    Enumerating pairs below independently checks coverage. The sparse
    schedule in the proof builds occupied groups by sorted joins instead.
    """
    x, alpha, y = np.asarray(x), np.asarray(alpha), np.asarray(y)
    marks = tuple(y if marks is None else marks)
    if not set(y) <= set(marks) or not len(y) or set(x) & set(y):
        raise ValueError("need nonempty marked poles disjoint from rows")
    scale = max(abs(int(z)) for z in (*x, *marks)) + 1
    width = 2 << scale.bit_length()
    origin = -width // 2
    frame = fold(x, alpha, marks, degree, origin, width)
    raw = alpha[:, None] / (x[:, None] - y)
    beta = 1 / np.linalg.norm(raw, axis=0)
    exact = raw * beta
    result = np.zeros((frame.basis.shape[1], len(y)))
    seen = np.zeros_like(exact, dtype=int)
    largest = 0.0
    size = width
    while size:
        bx, by = (x - origin) // size, (y - origin) // size
        for offset in (-3, -2, 2, 3) + ((-1, 1) if size == 1 else ()):
            for i in set(bx).intersection(set(by + offset)):
                j = i - offset
                if abs(i // 2 - j // 2) > 1:
                    continue
                ix, iy = np.flatnonzero(bx == i), np.flatnonzero(by == j)
                seen[np.ix_(ix, iy)] += 1
                a, b = alpha[ix], beta[iy]
                dist = offset * size
                largest = max(largest, np.linalg.norm(a)*np.linalg.norm(b)/abs(dist))
                tx = (2*(x[ix] - origin - i*size) - size + 1) / size
                ty = (2*(y[iy] - origin - j*size) - size + 1) / size
                # Each term is an outer product, with no individual A entry queried.
                u = frame.basis[ix].T @ (a[:, None] * np.vander(tx, degree+1, increasing=True))
                v = b[:, None] * np.vander(ty, degree+1, increasing=True)
                for d in range(1 if size == 1 else degree+1):
                    for e in range(d+1):
                        factor = comb(d, e)*(-1)**e / (dist*(2*int(offset))**d)
                        result[:, iy] += factor * np.outer(u[:, e], v[:, d-e])
        size //= 2
    if not np.all(seen == 1):
        raise AssertionError("each row/pole pair must be covered exactly once")
    return Crossing(frame, exact, result, largest,
                    12 * width.bit_length() * (degree+1)**2)


def staircase(rows, degree, positions):
    """Closed-form row masses for the staircase, avoiding overflow."""
    p = np.r_[1., np.cumprod(1 - .5 / np.arange(1, rows+1))]
    x = rows - 2*np.arange(rows+1)
    return crossing(x, np.sqrt(p*p[::-1]), rows-1-2*np.asarray(positions), degree)


def folded_induction(shape, degree):
    """Apply approximate swaps to all inputs, keeping every failure channel.

    Each edge owns one extra direction for the receiving vertex's failure
    space. Later nodes act as identity there. This is an abstract dilation
    for checking composition, not a simulation of a specific loader.
    """
    from induction_swaps import (
        Swap, apply_cut, block, cuts, initial_columns, successor, swaps_at_cut,
        terminal,
    )
    from streaming_induction import induction_bases

    rays, initial = initial_columns(shape)
    state = np.vstack((initial, np.zeros_like(initial)))
    for l, m, r in cuts(0, sum(shape)+1):
        groups = defaultdict(list)
        for edge in swaps_at_cut(rays, l, m, r):
            s, w, y = successor(rays[edge.source])
            groups[s, w].append((edge.source, y, edge.target))
        swaps = []
        for (s, w), arrivals in groups.items():
            xs, _, a = block(w[:s])
            poles = [y for _, y, _ in arrivals]
            probe = crossing(xs, a[:, 0], poles, degree, marks=w[l:r-1])
            top, failure = probe.amplified_isometry()
            columns = np.vstack((top, failure))
            target = arrivals[0][2] + tuple(len(rays)+i for i, _, _ in arrivals)
            for j, (source, _, _) in enumerate(arrivals):
                swaps.append(Swap(source, target, columns[:, j]))
        state = apply_cut(state, swaps)
    exits = {terminal(ray): i for i, ray in enumerate(rays) if successor(ray) is None}
    index = [exits[out] for out in induction_bases(shape)[1]]
    return state[index], np.delete(state[:len(rays)], index, axis=0), state[len(rays):]


if __name__ == "__main__":
    for degree in (2, 4, 8, 12, 20):
        c = staircase(1024, degree, [511, 512])
        top, garbage = c.amplified()
        print(degree, c.compressed.shape[0], np.linalg.norm(c.expanded()-c.exact, 2),
              np.linalg.norm(top-c.exact, 2), garbage)


def folded_fourier(n, degree):
    """All clean QFT amplitudes and the Gram matrix of the leaked outputs.

    Each outer level gets a disjoint failure sector, frozen thereafter.
    Transversal words are in lexicographic order with the newest index last.
    """
    from streaming_induction import added_row, fourier_basis, induction_bases, tableaux

    active = {((), (), ()): np.ones(1)}
    lost = np.zeros((1, 1))
    for m in range(1, n+1):
        lost = np.kron(lost, np.eye(m))
        updated = {}
        for shape in sorted({s for s, _, _ in active}):
            inputs, outputs = induction_bases(shape)
            clean, internal, failure = folded_induction(shape, degree)
            for right in tableaux(shape):
                src = np.zeros((len(inputs), len(lost)))
                for h, (i, left) in enumerate(inputs):
                    src[h, i-1::m] = active[shape, left, right]
                bad = np.vstack((internal, failure)) @ src
                lost += bad.T @ bad
                for out, row in zip(outputs, clean @ src):
                    key = out.endpoint, out.word, right + (added_row(shape, out.endpoint),)
                    if key in updated:
                        raise AssertionError("right tableau did not identify the old shape")
                    updated[key] = row
        active = updated
    return np.array([active[key] for key in fourier_basis(n)]), lost
