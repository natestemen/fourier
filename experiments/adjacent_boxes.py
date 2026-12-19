"""Noniterative dyadic launch for an orthogonal interlacing matrix.

The schedule and prefix sums use integer or rational arithmetic. The small
reference builds the actual launch columns, including misses and rejections,
in floating point. Neither interface assumes a circuit price for a lookup.
"""
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import isqrt, pi, prod, sin, sqrt

import numpy as np


@dataclass(frozen=True)
class Plan:
    capacity: int
    bits: int
    rounds: int
    rank_bits: int
    descriptor_bits: int

    @property
    def descriptors(self):
        return 2*self.bits

    @property
    def scale(self):
        return sin(pi/(4*self.rounds+2))

    @property
    def per_particle(self):
        """Computed probability angles in a walk, excluding wedge and public words."""
        return (2*self.rounds+1)*(2*self.rank_bits+1)

    @property
    def public_per_particle(self):
        """Padded public boundary angles for all uniform descriptor launches."""
        return (4*self.rounds+2)*self.descriptor_bits


def plan(capacity, bits):
    if any(type(x) is not int or x < 1 for x in (capacity, bits)):
        raise ValueError("positive integer capacity and coordinate width required")
    return Plan(capacity, bits, (11*bits+4)//5, (capacity-1).bit_length(),
                (2*bits-1).bit_length())


@dataclass(frozen=True)
class Precision:
    angle_bits: int
    mass_bits: int
    prefix_bits: int
    weighted_bits: int
    flag_bits: int
    operand_bits: int
    slots: int
    synthesis_per_slot: F
    arithmetic: F


def precision(capacity, bits, error):
    """One exterior slot, allowing the maximum number of particles."""
    cfg = plan(capacity, bits)
    xi = F(error)
    if not 0 < xi <= F(1, 2):
        raise ValueError("error must be in (0, 1/2]")
    k, d, f = capacity, bits, capacity.bit_length()
    unit = 2 + 4*(isqrt(12*d-1)+1) + 3*(cfg.rank_bits+cfg.descriptor_bits+1)
    coefficient = k*((8*cfg.rounds+2)*unit + 3*f)
    goal = 2*coefficient/xi
    b = max(8+(d-1).bit_length(), ((goal.numerator-1)//goal.denominator).bit_length())
    mass = b+2*d
    prefix = mass+2*d+f+1
    weighted = prefix+d+7
    calls = k*(cfg.per_particle+cfg.public_per_particle+2*f)
    slots = calls*(b+1)
    return Precision(b, mass, prefix, weighted, b+4+2*weighted+1, 2*b+6,
                     slots, xi/(2*slots), F(coefficient, 1 << b))


def short_ratio(a, b, angle_bits):
    """Keep a common window of significant bits before applying CORDIC."""
    if not 0 <= a <= b or angle_bits <= 0:
        raise ValueError("expected nonnegative ordered masses and positive angle bits")
    shift = max(0, b.bit_length()-2*angle_bits-6)
    return a >> shift, b >> shift


@dataclass(frozen=True)
class Prefix:
    """Reference for the two sorted moment fields."""
    coordinates: tuple
    weight: tuple
    moment: tuple


def prefix(coordinates, masses):
    x, a = tuple(coordinates), tuple(masses)
    if (len(x) != len(a) or any(u >= v for u, v in zip(x, x[1:]))
            or any(v <= 0 for v in a) or any(u < 0 for u in x)):
        raise ValueError("sorted distinct coordinates and positive masses required")
    return Prefix(x, tuple(accumulate(a, initial=0)),
                  tuple(accumulate((u*v for u, v in zip(x, a)), initial=0)))


def factor(x, face, width):
    """60 R q(u) at the specified integer site."""
    ell = abs(2*x+1-2*face)
    if ell >= 2*width:
        raise ValueError("site outside the two boxes")
    return 100*width-64*ell if ell <= width else 57*width-21*ell


@dataclass(frozen=True)
class Window:
    """One side of a pair. side=-1 means strictly left of the face."""
    face: int
    width: int
    side: int

    def boundaries(self, table):
        start = self.face if self.side == 1 else self.face-self.width
        # At unit width the center is exactly on the internal split.
        return tuple(bisect_left(table.coordinates, u)
                     for u in (start, start+self.width//2, start+self.width))

    def cumulative(self, table, boundaries, stop):
        """Mass through a prefix of ranks, requiring only one new table row.

        The three rows at the window boundaries are held separately. The
        inputs are rational or integer. No absolute weighting is rounded.
        """
        lo, mid, hi = boundaries
        stop = min(hi, max(lo, stop))
        ans = 0
        for first, last, near in ((lo, mid, self.side == 1), (mid, hi, self.side == -1)):
            if stop <= first:
                continue
            end = min(stop, last)
            a = table.weight[end]-table.weight[first]
            c = table.moment[end]-table.moment[first]
            distance = self.side*(2*c+(1-2*self.face)*a)
            ans += (100*self.width*a-64*distance if near
                    else 57*self.width*a-21*distance)
        return ans


@dataclass(frozen=True)
class Pair:
    descriptor: int
    rows: tuple
    columns: tuple
    face: int
    width: int

    def assigned(self, x, y):
        if not self.width:
            return True
        return max(abs(2*x+1-2*self.face), abs(2*y+1-2*self.face)) >= self.width


def pairs(x, y, bits):
    """Only occupied box pairs. A finite pair can occur in several descriptors."""
    for level in range(bits):
        width = 1 << level
        a, b = {}, {}
        for i, value in enumerate(x):
            a.setdefault(value//width, []).append(i)
        for j, value in enumerate(y):
            b.setdefault(value//width, []).append(j)
        for i, row in a.items():
            for j in (i-1, i+1):
                if j not in b:
                    continue
                # The top level has just two boxes and needs no direction bit.
                tag = 2*level + int(i < j and level < bits-1)
                yield Pair(tag, tuple(row), tuple(b[j]), max(i, j)*width, width)
    if len(x) == len(y)+1:
        yield Pair(2*bits-1, tuple(range(len(x))), (len(y),), 0, 0)


def _masses(x, y):
    return tuple(F(prod(abs(t-u) for u in y), prod(abs(t-u) for u in x if u != t))
                 for t in x)


@dataclass(frozen=True)
class Launch:
    schedule: Plan
    target: np.ndarray
    left: np.ndarray
    right: np.ndarray
    max_accept: float

    def walk(self):
        """All right source columns after amplification, before undoing L."""
        state = self.right.copy()
        for _ in range(self.schedule.rounds):
            state -= 2*self.left @ (self.left.T @ state)
            state = 2*self.right @ (self.right.T @ state) - state
        return state


def launch(x, y, *, capacity=None, bits=None):
    """Dense ideal check. Tag, row and column jointly name a common label."""
    x, y = tuple(x), tuple(y)
    k, star = len(x), len(x) == len(y)+1
    if (not k or not (star or len(y) == k)
            or any(type(a) is not int or a < 0 for a in x+y)):
        raise ValueError("nonempty square or star integer data required")
    order = tuple(t for pair in (zip(x, y) if star else zip(y, x)) for t in pair)
    order += x[-1:] if star else ()
    if any(a >= b for a, b in zip(order, order[1:])):
        raise ValueError("the coordinates must interlace strictly")
    cfg = plan(k if capacity is None else capacity,
               max(1, x[-1].bit_length()) if bits is None else bits)
    if k > cfg.capacity or x[-1].bit_length() > cfg.bits:
        raise ValueError("public capacities exceeded")
    a, b = _masses(x, y), _masses(y, x)
    tx, ty = prefix(x, a), prefix(y, b)
    target = np.array([[sqrt(a[i]*b[j])/(u-v) for j, v in enumerate(y)]
                       for i, u in enumerate(x)])
    if star:
        target = np.column_stack((target, np.sqrt(np.array(a, dtype=float))))
    # Common successes, right rejects, then two private failure blocks.
    count = cfg.descriptors
    size = count*k*k
    left = np.zeros((2*size+2*k*count, k))
    right = np.zeros_like(left)
    missed = np.ones((2, count, k), dtype=bool)
    largest = 0.
    for p in pairs(x, y, cfg.bits):
        ii, jj = p.rows, p.columns
        if p.width:
            face, width = p.face, p.width
            direction = 1 if x[ii[0]] >= face else -1
            wx, wy = Window(face, width, direction), Window(face, width, -direction)
            mx = wx.cumulative(tx, wx.boundaries(tx), k)
            my = wy.cumulative(ty, wy.boundaries(ty), k)
            qx = {i: factor(x[i], face, width) for i in ii}
            qy = {j: factor(y[j], face, width) for j in jj}
        else:
            mx = my = F(1)
            qx, qy = dict.fromkeys(ii, 1), dict.fromkeys(jj, 1)
        missed[0, p.descriptor, list(ii)] = False
        missed[1, p.descriptor, list(jj)] = False
        for i in ii:
            for j in jj:
                row = (p.descriptor*k+i)*k+j
                left[row, i] = sqrt((b[j] if p.width else 1)*qy[j]/(my*count))
                amp = sqrt(a[i]*qx[i]/(mx*count))
                if not p.width:
                    accept = cfg.scale*count
                elif p.assigned(x[i], y[j]):
                    accept = cfg.scale*count*sqrt(mx*my/(qx[i]*qy[j]))/(x[i]-y[j])
                else:
                    accept = 0.
                largest = max(largest, abs(accept))
                right[row, j] = amp*accept
                right[row+size, j] = amp*sqrt(1-accept**2)
    for side, matrix in enumerate((left, right)):
        for tag, i in zip(*np.nonzero(missed[side])):
            matrix[2*size+(side*count+tag)*k+i, i] = 1/sqrt(count)
    return Launch(cfg, target, left, right, largest)


if __name__ == "__main__":
    for n in (10**3, 10**4, 10**5, 250_000, 10**6):
        cfg = plan(1+(isqrt(1+8*n)-1)//2, (2*n).bit_length())
        print(f"n={n} K={cfg.capacity} d={cfg.bits} t={cfg.rounds} "
              f"computed_angles={cfg.per_particle} public_angles<={cfg.public_per_particle}")
