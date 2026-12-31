"""Batched inverse-CDF launches for the interlacing exterior walk.

The emitter implements the variable uniform sampler in elementary gates.
The reference uses sorted joins for the reversible label/offset map. It
computes the clean amplitudes of both finite comparison coins analytically,
then simulates the outer reflections with all private failures retained.
The full walk is a numerical reference.
"""
from dataclasses import dataclass
from itertools import accumulate
from math import isqrt, pi, sin, sqrt

import numpy as np

from .adjacent_boxes import _masses
from .balanced_box_launch import boxes
from .compressed_masses import residues
from .exterior_angles import _scaled_root, _sum
from .packed_children import sine_square
from .reversible_gate_ir import BooleanBuilder


def _controlled_h(c, control, target):
    # U Z U† = H, where U = S H T H S† up to phase.
    for gate in (c.sdg, c.h, c.tdg, c.h, c.s, c.h):
        gate(target)
    c.xor_into(control, target)
    for gate in (c.h, c.sdg, c.h, c.t, c.h, c.s):
        gate(target)


def _threshold_bits(b, m, precision):
    """Compute the active Hadamard mask and floor(2**p sqrt(size/(4m)))."""
    below = _sum(b, m, (1,)+(0,)*(len(m)-1), 1)
    active = [0] * (len(m)+1)
    for i in reversed(range(len(m))):
        active[i] = b.bor(active[i+1], below[i])
    # The next power of two can need one bit more than the proposal.
    size = tuple(b.bxor(a, t) for a, t in zip([1]+active[:-1], active, strict=True))

    # 1 <= size/m < 2, so there is just one integer bit. Use signed
    # non-restoring division, keeping the remainder in [-m,m).
    den = m + (0,)
    remainder = _sum(b, size, den, 1)
    digits = (1, 0)
    for _ in range(2*precision-2):
        nonnegative = b.bnot(remainder[-1])
        remainder = _sum(b, (0,)+remainder[:-1], den, nonnegative)
        digits = (b.bnot(remainder[-1]),) + digits
    return active[:-1], _scaled_root(b, digits, 0)


def emit_uniform(c, mass, proposal, coin, flag):
    """Emit U_M on equally wide mass and proposal registers.

    The proposal, coin and flag are signal wires, initially zero for
    preparation. Zero mass uses the same extension as mass one. All
    other work is released exactly, including on dirty signal inputs.
    """
    mass, proposal, coin = tuple(mass), tuple(proposal), tuple(coin)
    if not coin or not mass or len(mass) != len(proposal):
        raise ValueError("positive widths and equal mass and proposal widths required")
    wires = mass + proposal + coin + (flag,)
    if len(set(wires)) != len(wires):
        raise ValueError("sampler wires must be disjoint")

    b = BooleanBuilder(c)
    m = b.mux(b.any_bits(mass), mass, b.const(1, len(mass)))
    active, threshold = _threshold_bits(b, m, len(coin))

    def prepare():
        # The two operations are commuting involutions on disjoint signals.
        for take, bit in zip(active, proposal, strict=True):
            _controlled_h(c, take, bit)
        for bit in coin:
            c.h(bit)
        tmp = BooleanBuilder(c)
        c.xor_into(tmp.ult(coin, threshold), flag)
        tmp.uncompute()
        for bit in coin:
            c.h(bit)

    prepare()
    mark = BooleanBuilder(c)
    c.z(mark.all_bits((mark.ult(proposal, m), mark.bnot(mark.any_bits(coin)), flag)))
    mark.uncompute()
    prepare()
    reflect = BooleanBuilder(c)
    c.z(reflect.any_bits(proposal + coin + (flag,)))
    reflect.uncompute()
    prepare()
    c.x(flag)
    b.uncompute()


def uniform_threshold(mass, precision):
    """Proposal range and threshold for the one-round uniform sampler."""
    if any(type(v) is not int or v < 1 for v in (mass, precision)):
        raise ValueError("positive integer mass and precision required")
    size = 1 << (mass - 1).bit_length()
    return size, isqrt((size << (2 * precision)) // (4 * mass))


def clean_amplitude(mass, precision):
    """Overlap with uniform [0,mass) and clean coin after one reflection pair."""
    size, threshold = uniform_threshold(mass, precision)
    nu = sqrt(mass / size) * (threshold / (1 << precision))
    return (3 - 4 * nu**2) * nu


def _predecessors(keys, queries):
    """One sorted join. Sources precede equal queries. Missing rank is -1."""
    records = [(x, 0, i) for i, x in enumerate(keys)]
    records.extend((x, 1, j) for j, x in enumerate(queries))
    ranks = [-1] * len(queries)
    last = -1
    for _, request, i in sorted(records):
        if request:
            ranks[i] = last
        else:
            last = i
    return ranks


@dataclass(frozen=True)
class Window:
    """Half-open interval in cumulative integer mass coordinates."""
    start: int
    stop: int

    @property
    def mass(self):
        return self.stop - self.start


class Prefix:
    def __init__(self, coordinates, masses):
        self.coordinates, self.masses = tuple(coordinates), tuple(masses)
        if (len(self.coordinates) != len(self.masses)
                or any(type(x) is not int or x < 0 for x in self.coordinates)
                or any(a >= b for a, b in zip(self.coordinates, self.coordinates[1:]))
                or any(type(m) is not int or m < 1 for m in self.masses)):
            raise ValueError("sorted distinct sites and positive integer masses required")
        self.sums = tuple(accumulate(self.masses, initial=0))

    def windows(self, intervals):
        """Two endpoint predecessors per requested coordinate interval [a,b)."""
        edges = []
        for a, b in intervals:
            if b < a:
                raise ValueError("reversed window")
            edges.extend((a - 1, b - 1))
        values = iter(self.sums[i + 1] for i in _predecessors(self.coordinates, edges))
        return [Window(a, b) for a, b in zip(values, values)]

    def transport(self, windows, coins, labels, overflow=None, *, inverse=False):
        """Reversible CDF permutation on a batch, including dirty targets.

        XOR overflow and the selected rank into separate targets. Subtract
        the local interval start using only the *new* label. In reverse order
        this also inverts the extension on overflow coins and missing ranks.
        """
        modulus = 1 << self.sums[-1].bit_length()
        windows, coins, labels = list(windows), list(coins), list(labels)
        overflow = [0] * len(coins) if overflow is None else list(overflow)
        if (len(windows) != len(coins) or len(labels) != len(coins)
                or len(overflow) != len(coins) or any(b not in (0, 1) for b in overflow)
                or any(not 0 <= r < modulus for r in coins)
                or any(q < 0 for q in labels)):
            raise ValueError("bad batch or coin register")

        def select():
            # Test the window before assigning the rank. No modular overflow
            # in this key: the invalid range uses the fixed default rank zero.
            keys = [w.start + r if r < w.mass else -1 for w, r in zip(windows, coins)]
            ranks = _predecessors(self.sums[:-1], keys)
            for i, rank in enumerate(ranks):
                overflow[i] ^= int(coins[i] >= windows[i].mass)
                labels[i] ^= max(0, rank)

        def shift(sign):
            # Gather starts by label, guarding out-of-range (dirty) labels.
            ranks = _predecessors(range(len(self.masses)), labels)
            for i, rank in enumerate(ranks):
                if rank == labels[i]:
                    start = self.sums[rank] - windows[i].start
                    coins[i] = (coins[i] + sign * start) % modulus

        if inverse:
            shift(1)
            select()
        else:
            select()
            shift(-1)
        return coins, labels, overflow

    def clean(self, window, rank, precision):
        """Coefficient after label selection and inverse uniform erasure."""
        if not window.start <= self.sums[rank] < window.stop:
            return 0.
        m = self.masses[rank]
        return (clean_amplitude(window.mass, precision) * sqrt(m / window.mass)
                * clean_amplitude(m, precision))


@dataclass(frozen=True)
class Launch:
    target: np.ndarray
    left: np.ndarray
    right: np.ndarray
    descriptors: int
    precision: int

    @property
    def rounds(self):
        return 4 * self.descriptors

    @property
    def scale(self):
        return sin(pi / (4 * self.rounds + 2))

    @property
    def error_bound(self):
        """One particle, including private failures, before inverting L."""
        return ((8 * self.rounds + 2) * 18) / (1 << self.precision)

    def walk(self):
        state = self.right.copy()
        for _ in range(self.rounds):
            state -= 2 * self.left @ (self.left.T @ state)
            state = 2 * self.right @ (self.right.T @ state) - state
        return state


def launch(x, y, *, bits, precision, compressed=False):
    """Both finite launch isometries with one private reject row per source.

    Use the compressed multipole tree when requested. Otherwise floor exact
    rational residues to a common grid. The star is last.
    """
    x, y = tuple(x), tuple(y)
    k, star = len(x), len(x) == len(y) + 1
    if (type(bits) is not int or bits < 1 or type(precision) is not int or precision < 5
            or not k or len(y) not in (k - 1, k)
            or any(type(t) is not int or not 0 <= t < 1 << bits for t in x + y)):
        raise ValueError("invalid layout, coordinates, or precision below five bits")
    order = tuple(t for pair in (zip(x, y) if star else zip(y, x)) for t in pair)
    order += x[-1:] if star else ()
    if any(a >= b for a, b in zip(order, order[1:])):
        raise ValueError("strictly interlacing coordinates required")

    j_count = 1 << (4 * bits + 2).bit_length()
    rounds = 4 * j_count
    # Z / 2^(2p) approximates (J sin theta)^2 to absolute error ≤ 2^(-2p).
    z = sine_square(2 * rounds + 1, 2 * (precision + j_count.bit_length() - 1))
    a, b = _masses(x, y), _masses(y, x)
    unit = 1 << (precision + 2 * bits + 2)
    if compressed:
        mx, my = residues(x, y, bits, precision)
    else:
        mx, my = [int(m * unit) for m in a], [int(m * unit) for m in b]
    tx, ty = Prefix(x, mx), Prefix(y, my)
    target = np.array([[sqrt(a[i] * b[j]) / (u - v) for j, v in enumerate(y)]
                       for i, u in enumerate(x)])
    if star:
        target = np.column_stack((target, [sqrt(m) for m in a]))

    # Every pair has a unique descriptor. All unshared components (miss,
    # sampler garbage and gap rejects) occupy side-private, source-private
    # orthogonal spaces and can be compressed without changing either Gram.
    left = np.zeros((k * k + 2 * k, k))
    right = np.zeros_like(left)
    rectangles = tuple(boxes(x, y, bits))
    rows = tx.windows((x[r.rows[0]], x[r.rows[-1]] + 1) for r in rectangles)
    cols = ty.windows((y[r.columns[0]], y[r.columns[-1]] + 1)
                      if r.columns[0] < len(y) else (0, 0) for r in rectangles)
    for rect, wx, wy in zip(rectangles, rows, cols):
        for i in rect.rows:
            for j in rect.columns:
                pos = k * i + j
                is_star = j == len(y)
                gap = 1 if is_star else x[i] - y[j]
                partner = 1 if is_star else ty.clean(wy, j, precision)
                mass = unit if is_star else wy.mass
                threshold = isqrt(z * wx.mass * mass // (unit * gap)**2)
                if threshold >= 1 << precision:
                    raise ArithmeticError("gap flag exceeds its slack")
                accept = threshold / (1 << precision)
                left[pos, i] = partner / sqrt(j_count)
                right[pos, j] = (tx.clean(wx, i, precision) / sqrt(j_count)
                                 * (accept if gap > 0 else -accept))
    for side, matrix in enumerate((left, right)):
        for i in range(k):
            matrix[k * k + side * k + i, i] = sqrt(1 - matrix[:, i] @ matrix[:, i])
    return Launch(target, left, right, j_count, precision)
