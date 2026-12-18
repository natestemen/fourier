"""Analytic reference for a balanced dyadic interlacing walk.

The positive iteration uses only sums on matched boxes. For small instances
we also materialize the full, unprojected launch isometries in floating
point. The public schedule and the angle sweep are integer calculations.
Neither path compiles gates or measures a circuit crossover.
"""

from dataclasses import dataclass
from math import isqrt, pi, prod, sin, sqrt

import numpy as np

if __package__:
    from .slab_crossover import Comparison, compare
else:
    from slab_crossover import Comparison, compare


@dataclass(frozen=True)
class Plan:
    capacity: int
    bits: int
    sign_bound: int
    rounds: int
    terms: int
    descriptor_bits: int

    @property
    def scale(self):
        return sin(pi/(4*self.rounds+2))

    @property
    def per_particle(self):
        # The right launch alone rotates a gap flag.
        return (2*self.rounds+1)*(2*(self.bits+self.descriptor_bits)+1)


def plan(capacity, bits):
    """Choose the witness length and amplification rounds from public caps."""
    if any(type(v) is not int or v <= 0 for v in (capacity, bits)):
        raise ValueError("positive mode capacity and coordinate bits required")
    c = 1+(capacity-1).bit_length()
    rounds = (22*c+6)//7
    # sqrt(2K) (3/4)^e <= 1/2. The witness sums powers 0 through e-1.
    terms, left, right = 0, 8*capacity, 1
    while left > right:
        terms += 1
        left *= 9
        right *= 16
    # Two singletons, four offsets at each of d-1 scales, star, failure.
    return Plan(capacity, bits, c, rounds, terms, (4*bits-1).bit_length())


@dataclass(frozen=True)
class Box:
    descriptor: int
    rows: tuple
    columns: tuple
    gap: int


def _groups(nodes, level):
    groups = {}
    for i, a in enumerate(nodes):
        groups.setdefault(a >> level, []).append(i)
    return {key: tuple(indices) for key, indices in groups.items()}


def boxes(x, y, bits):
    """Enumerate occupied rectangles. Gaps use full integer box endpoints."""
    iy = {a: j for j, a in enumerate(y)}
    for i, a in enumerate(x):
        for tag, step in enumerate((-1, 1)):
            if a-step in iy:
                yield Box(tag, (i,), (iy[a-step],), 1)
    for level in range(bits-1):
        rows, columns = _groups(x, level), _groups(y, level)
        for start, ix in rows.items():
            for offset, step in enumerate((-3, -2, 2, 3)):
                end = start-step
                if end in columns and abs(start//2-end//2) == 1:
                    gap = (abs(step)-1)*(1 << level)+1
                    yield Box(2+4*level+offset, ix, columns[end], gap)
    if len(x) == len(y)+1:
        yield Box(4*bits-2, tuple(range(len(x))), (len(y),), 1)


def _weights(xs, ys):
    return np.array([sqrt(prod(abs(x-y) for y in ys) /
                          prod(abs(x-a) for a in xs if x != a)) for x in xs])


def _witness(rectangles, alpha, beta, cfg):
    """Iterate z <- 1 + H z/nu using the two rank-one block products."""
    u, v = np.ones_like(alpha), np.ones_like(beta)
    work = [(list(b.rows), list(b.columns), cfg.scale/b.gap) for b in rectangles]
    for _ in range(cfg.terms-1):
        new_u, new_v = np.ones_like(u), np.ones_like(v)
        au, bv = alpha*u, beta*v
        for i, j, factor in work:
            new_u[i] += factor*alpha[i]*bv[j].sum()
            new_v[j] += factor*beta[j]*au[i].sum()
        u, v = new_u, new_v
    return u, v


@dataclass(frozen=True)
class Launch:
    schedule: Plan
    target: np.ndarray
    envelope: np.ndarray
    u: np.ndarray
    v: np.ndarray
    left_descriptors: np.ndarray
    right_descriptors: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def walk(self):
        """All source columns after the two reflections, before undoing L."""
        state = self.right.copy()
        for _ in range(self.schedule.rounds):
            state -= 2*self.left @ (self.left.T @ state)
            state = 2*self.right @ (self.right.T @ state) - state
        return state


def launch(x, y, *, capacity=None, bits=None):
    """Build both isometries. In the star case the extra column is last.

    Rows of the launch matrices are indexed by the common (x,y) pairs,
    the right reject copies of those pairs, then private left and right
    failures. Each pair uniquely determines its common descriptor.
    """
    x, y = tuple(x), tuple(y)
    k, star = len(x), len(x) == len(y)+1
    if not k or not (star or k == len(y)):
        raise ValueError("expected nonempty square or star geometry")
    if any(type(a) is not int or a < 0 for a in x+y):
        raise ValueError("nonnegative integer coordinates required")
    ordered = (tuple(z for pair in zip(x, y) for z in pair)+(x[-1],)
               if star else tuple(z for pair in zip(y, x) for z in pair))
    if any(a >= b for a, b in zip(ordered, ordered[1:])):
        raise ValueError("coordinates must strictly interlace")
    cfg = plan(k if capacity is None else capacity,
               max(1, x[-1].bit_length()) if bits is None else bits)
    if k > cfg.capacity or x[-1].bit_length() > cfg.bits:
        raise ValueError("geometry exceeds the public caps")
    alpha, beta = _weights(x, y), _weights(y, x)
    gaps = np.array([[a-b for b in y] for a in x], dtype=float)
    if star:
        beta = np.append(beta, 1.)
        gaps = np.column_stack((gaps, np.ones(k)))
    target = np.outer(alpha, beta)/gaps
    rectangles = tuple(boxes(x, y, cfg.bits))
    u, v = _witness(rectangles, alpha, beta, cfg)
    envelope = np.zeros_like(target)
    left_d = np.zeros((k, 1 << cfg.descriptor_bits))
    right_d = np.zeros_like(left_d)
    left = np.zeros((2*k*k+2*k, k))
    right = np.zeros_like(left)
    for box in rectangles:
        i, j, tag = list(box.rows), list(box.columns), box.descriptor
        au, bv = (alpha*u)[i], (beta*v)[j]
        left_d[i, tag] = alpha[i]*bv.sum()*cfg.scale/(box.gap*u[i])
        right_d[j, tag] = beta[j]*au.sum()*cfg.scale/(box.gap*v[j])
        # Conditional coordinate probabilities within the chosen partner.
        px, py = au/au.sum(), bv/bv.sum()
        for a, row in enumerate(i):
            for b, col in enumerate(j):
                envelope[row, col] = alpha[row]*beta[col]/box.gap
                label = k*row+col
                left[label, row] = sqrt(left_d[row, tag]*py[b])
                amp = sqrt(right_d[col, tag]*px[a])
                accepted = box.gap/gaps[row, col]
                right[label, col] = amp*accepted
                right[label+k*k, col] = amp*sqrt(1-accepted**2)
    failure = 4*cfg.bits-1
    for side, (matrix, descriptors) in enumerate(((left, left_d), (right, right_d))):
        descriptors[:, failure] = 1-descriptors.sum(axis=1)
        if np.any(descriptors[:, failure] < 0):
            raise ArithmeticError("negative private failure mass")
        for i in range(k):
            matrix[2*k*k+side*k+i, i] = sqrt(descriptors[i, failure])
    return Launch(cfg, target, envelope, u, v, left_d, right_d, left, right)


@dataclass(frozen=True)
class Score:
    grid: Comparison
    schedule: Plan

    @property
    def total(self):
        return self.grid.transfers + self.grid.particles*self.schedule.per_particle


def sweep(n, max_chunks=64):
    """Optimize the balanced angle count, independently of the original sweep."""
    if any(type(v) is not int or v < 2 for v in (n, max_chunks)):
        raise ValueError("no admissible chunk count")
    cfg = plan(1+(isqrt(1+8*n)-1)//2, (2*n).bit_length())
    return min((Score(compare(n, m), cfg) for m in range(2, min(n, max_chunks)+1)),
               key=lambda score: score.total)


if __name__ == "__main__":
    print("Selected angle slots only. Witness arithmetic, table access and synthesis excluded.")
    print("n    M    rounds    terms    angles/particle    balanced/direct    box/direct*")
    for size in (100, 1000, 10000, 100000, 200000, 250000, 1000000, 3000000, 10000000):
        result = sweep(size)
        p, g = result.schedule, result.grid
        print(size, g.chunks, p.rounds, p.terms, p.per_particle,
              f"{result.total/g.direct:.3f}", f"{g.box_total/g.direct:.3f}")
    print("* Original walk evaluated at the same chunk count.")
