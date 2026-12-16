"""Small dense checks of a simultaneous color-query layer on balanced inputs."""

from fractions import Fraction
from itertools import combinations
from math import comb, cosh, sin, sinh, sqrt

import numpy as np


def balanced(n):
    return tuple(sum(1 << i for i in s) for s in combinations(range(n), n // 2))


def sign(z):
    """Vacuum sign, extended to unbalanced decoder outputs."""
    return (-1) ** sum((z >> i) & 3 == 3 for i in range(0, z.bit_length(), 2))


def whole_pairs(selector):
    return sum(3 << (2 * i) for i in range(selector.bit_length()) if selector >> i & 1)


def exact_masks(k):
    """Masks in affine coordinates, before using the global complement."""
    if k % 2:
        return tuple(map(whole_pairs, range(1 << k)))
    if k % 4:
        return tuple(whole_pairs(x) | (1 << (2 * k - 2)) for x in range(1 << (k - 1)))
    return tuple(whole_pairs(x | ((1 ^ (x.bit_count() % 2)) << (k - 1)))
                 for x in range(1 << (k - 1)))


def exact_slots_from_truth_table(n):
    """Find the least max cost of an invariant class, using all actual sign flips."""
    words = balanced(n)
    positive = [z for z in words if sign(z) == 1]
    negative = [z for z in words if sign(z) == -1]
    forbidden = {a ^ b for a in positive for b in negative}
    allowed = [e for e in range(1 << n) if e.bit_count() % 2 == 0 and e not in forbidden]
    # Modding out complementation is optional here since both representatives
    # are charged at their shared minimum cost.
    orbit = [s for s in range(1 << n) if all((e & s).bit_count() % 2 == 0 for e in allowed)]
    unseen = set(range(1 << n))
    costs = []
    while unseen:
        s = next(iter(unseen))
        block = [s ^ a for a in orbit]
        unseen.difference_update(block)
        costs.append(max(min(x.bit_count(), n - x.bit_count()) for x in block))
    return min(costs), set(allowed)


def walsh(amplitudes):
    """Unnormalized real Walsh matrix applied by pairwise sums and differences."""
    out = np.array(amplitudes, dtype=float, copy=True)
    width = 1
    while width < len(out):
        view = out.reshape(-1, 2, width)
        a, b = view[:, 0].copy(), view[:, 1].copy()
        view[:, 0], view[:, 1] = a + b, a - b
        width *= 2
    return out


def direct_decoder(n, t, z):
    """Simulate the query superposition, complement phases and final Walsh step."""
    masks = [s for s in range(1 << n) if min(s.bit_count(), n - s.bit_count()) <= t]
    state = np.zeros(1 << n)
    for s in masks:
        flip = s.bit_count() > n // 2
        short = (s ^ ((1 << n) - 1)) if flip else s
        state[s] = (-1) ** ((z & short).bit_count() + flip * (n // 2))
    return walsh(state) ** 2 / ((1 << n) * len(masks))


def shell_ratios(n, z):
    """Coefficients of the grouped pair polynomial, divided by shell sizes."""
    d = sum((z >> i) & 3 == 3 for i in range(0, n, 2))
    poly = np.array([1], dtype=object)
    for _ in range(d):
        poly = np.convolve(poly, [1, 0, -6, 0, 1])
    for _ in range(n // 2 - 2 * d):
        poly = np.convolve(poly, [1, 0, 1])
    return np.array([coef / comb(n, i) for i, coef in enumerate(poly)])


def pair_overlap(a, b, theta, phi, s):
    c, v = cosh(s / 2), sinh(s / 2)
    x = sin((theta - phi) / 2)
    return (c * c * (1 - x * x) + a * b * v * v * sin((theta + phi) / 2) ** 2
            + 0.5j * c * v * (a + b) * (sin(theta) - sin(phi)))


def spin_masses(n):
    """At magnetization zero, J^2 = J_- J_+ = k I + Johnson adjacency."""
    k = n // 2
    words = balanced(n)
    matrix = np.array([[int((z ^ y).bit_count() == 2) for y in words] for z in words])
    values, vectors = np.linalg.eigh(k * np.eye(len(words)) + matrix)
    spins = np.rint((np.sqrt(np.maximum(0, 1 + 4 * values)) - 1) / 2).astype(int)
    twists = np.array([[sign(z) * (-1) ** ((z & s).bit_count()) for s in range(1 << n)]
                       for z in words])
    mass = (vectors.T @ twists) ** 2 / len(words)
    return np.array([mass[spins == j].sum(axis=0) for j in range(k + 1)])


def response_walk(z, m, d):
    """Apply the address-space reflection walk to the uniform starting vector."""
    u = np.full(2 * m, 1 / sqrt(2 * m))
    phase = np.array([1 if ((z >> (2 * i)) & 3) in (1, 2) else -1
                      for i in range(2 * m)])
    v = u.copy()
    for _ in range(d):
        v *= phase
        v = 2 * (v @ u) * u - v
    return v @ u


def interpolated_difference(poly, m, j, degree):
    """Exact odd-part interpolation of a bounded-degree integer-grid polynomial."""
    top = (degree - 1) // 2
    h = min(2 * j + 1, 2 * (m - j) - 1) // (2 * top + 1)
    h -= 1 - h % 2
    nodes = [h * (2 * i + 1) for i in range(top + 1)]
    assert h > 0
    result = Fraction()
    for y in nodes:
        lo, hi = (2 * j + 1 - y) // 2, (2 * j + 1 + y) // 2
        term = Fraction(poly(hi) - poly(lo), y)
        for other in nodes:
            if y != other:
                term *= Fraction(1 - other ** 2, y ** 2 - other ** 2)
        result += term
    return result
