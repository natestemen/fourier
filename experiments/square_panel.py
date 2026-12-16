"""Whole signed panel via a common highest-weight space and two ordered QR frames.

This small dense implementation uses neither intermediate crossings nor skew
paths to construct its matrix. All occupations use increasing exterior order.
See docs/qft/recoupling/square-panel.md for the phase convention and conditioning examples.
"""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import comb, prod, sqrt
from typing import NamedTuple

import numpy as np


def _occupations(width, sign, d):
    if width < 0 or sign not in (-1, 1):
        raise ValueError("bad run")
    choices = combinations if sign < 0 else combinations_with_replacement
    for sites in choices(range(d), width):
        yield tuple(sites.count(i) for i in range(d))


def _weight_basis(factors, weight):
    choices = [tuple(_occupations(h, s, len(weight))) for h, s in factors]

    def visit(spec, residual):
        if len(spec) == len(choices):
            if not any(residual):
                yield spec
            return
        for occ in choices[len(spec)]:
            new = tuple(a-b for a, b in zip(residual, occ))
            if min(new) >= 0:
                yield from visit(spec+(occ,), new)

    return tuple(visit((), weight))


def _raising_operators(factors, basis):
    """Stack the simple raising operators from this weight, using occupied targets."""
    rows = {}
    for col, spec in enumerate(basis):
        for pos, ((_, sign), occ) in enumerate(zip(factors, spec)):
            for j, q in enumerate(occ[1:]):
                if not q or (sign < 0 and occ[j]):
                    continue
                target = occ[:j] + (occ[j]+1, q-1) + occ[j+2:]
                dest = j, spec[:pos] + (target,) + spec[pos+1:]
                if dest not in rows:
                    rows[dest] = np.zeros(len(basis))
                rows[dest][col] += 1. if sign < 0 else sqrt((occ[j]+1)*q)
    return np.array(list(rows.values())).reshape(len(rows), len(basis))


def _highest_coordinates(factors, basis):
    a = _raising_operators(factors, basis)
    if not len(a):
        return np.eye(len(basis))
    _, values, vt = np.linalg.svd(a, full_matrices=len(a) < len(basis))
    return vt[np.count_nonzero(values > 1e-10):]


def _one_root(factors, basis, i, j):
    """E_ij on the fixed panel weight space, in ordinary tensor order."""
    rows = {}
    for col, spec in enumerate(basis):
        for pos, ((_, sign), occ) in enumerate(zip(factors, spec)):
            if not occ[j] or (sign < 0 and occ[i]):
                continue
            target = list(occ)
            target[i] += 1
            target[j] -= 1
            key = spec[:pos] + (tuple(target),) + spec[pos+1:]
            if key not in rows:
                rows[key] = np.zeros(len(basis))
            rows[key][col] += ((-1)**sum(occ[i+1:j]) if sign < 0
                               else sqrt((occ[i]+1)*occ[j]))
    return np.array(list(rows.values())).reshape(len(rows), len(basis))


def row_gram(base, end, factors):
    """Compressed highest-weight projector, without the entire preceding carrier.

    The product order is lexicographic in i,j. Return the scalar from inactive
    rows separately, as it cancels in the normalized QR overlap.
    """
    base = base + (0,)*(len(end)-len(base))
    weight = tuple(x-y for x, y in zip(end, base))
    basis = _weight_basis(factors, weight)
    scalar = Fraction(1)
    gram = np.eye(len(basis))
    for i, j in combinations(range(len(end)), 2):
        if not weight[j]:
            continue
        delta = base[i]-base[j]+j-i
        if not weight[i]:
            scalar *= Fraction(delta-weight[j], delta)
            continue
        h = weight[i]-weight[j]
        root = _one_root(factors, basis, i, j)
        lam, vec = np.linalg.eigh(root.T @ root)
        q = np.rint((np.sqrt((h+1)**2 + 4*np.maximum(lam, 0)) - (h+1))/2).astype(int)
        if np.max(abs(q*(q+h+1)-lam), initial=0) > 1e-8:
            raise ArithmeticError("inconsistent root spectrum")
        coeffs = np.array([comb(delta-1, k)/comb(delta+h+k, k) for k in q])
        gram = gram @ ((vec*coeffs) @ vec.T)
    return basis, scalar, gram


def step_pivot_squared(inner, outer, sign):
    """Squared top-occupation overlap, with the row content shifts kept exact."""
    old = inner+(0,)*(len(outer)-len(inner))
    increments = tuple(t-s for s, t in zip(old, outer))
    result = Fraction(1)
    for i, k in enumerate(increments):
        for j in range(i):
            gap = old[j]-old[i]+i-j
            if sign < 0:
                if k and not increments[j]:
                    result *= Fraction(gap-1, gap)
            else:
                for t in range(1, k+1):
                    result *= Fraction(gap-t, gap+increments[j]-t+1)
    return result


class Frame(NamedTuple):
    chains: tuple
    coordinates: np.ndarray
    triangular: np.ndarray
    pivot_squares: tuple


def bordered_entry(gram, source, target, i, j):
    """One normalized overlap from a bordered determinant, for small tests."""
    a, b = source[:i], target[:j]
    x, y = source[i], target[j]
    ha, hb = gram[np.ix_(a, a)], gram[np.ix_(b, b)]
    border = np.block([[hb, -gram[np.ix_(b, a)], gram[np.ix_(b, [x])]],
                       [np.zeros((i, j)), ha, -gram[np.ix_(a, [x])]],
                       [gram[np.ix_([y], b)], -gram[np.ix_([y], a)], gram[y, x]]])
    norms = (np.linalg.det(ha) * np.linalg.det(hb)
             * np.linalg.det(gram[np.ix_(source[:i+1], source[:i+1])])
             * np.linalg.det(gram[np.ix_(target[:j+1], target[:j+1])]))
    return np.linalg.det(border)/sqrt(norms)


def _frame(base, order, factors, basis, coords, prefix):
    valid = []
    for index, spec in enumerate(basis):
        if spec[:len(prefix)] != prefix:
            continue
        old = base
        chain = ()
        pivot = Fraction(1)
        for pos in order:
            new = tuple(x+y for x, y in zip(old, spec[pos]))
            sign = factors[pos][1]
            if any(x < y for x, y in zip(new, new[1:])):
                break
            if sign > 0 and any(x < y for x, y in zip(old, new[1:])):
                break
            pivot *= step_pivot_squared(old, new, sign)
            chain += (tuple(x for x in new if x),)
            old = new
        else:
            valid.append((chain, index, pivot))
    if not valid:
        raise ValueError("empty signed sector")
    chains, indices, targets = zip(*sorted(valid, reverse=True))
    projected = coords[:, indices]
    r = np.linalg.cholesky(projected.T @ projected).T
    q = np.linalg.solve(r.T, projected.T).T
    return Frame(chains, q, r, targets)


def factor_panel(base, end, left, right):
    """Return the exchange matrix on compressed chains and both frames.

    The ambient tensor order is always prefix, left, right. The output frame
    grows through the right factors first, implementing the tensor flip by
    identification of labeled wires.
    """
    if not end or len(base) > len(end) or sum(end)-sum(base) != sum(h for h, _ in left+right):
        raise ValueError("incompatible endpoint sizes")
    d = len(end)
    base = base+(0,)*(d-len(base))
    heights = tuple(sum(x >= j for x in base) for j in range(1, base[0]+1))
    prefix = tuple((1,)*h+(0,)*(d-h) for h in heights)
    factors = tuple((h, -1) for h in heights)+left+right
    basis = _weight_basis(factors, end)
    if not basis:
        raise ValueError("empty signed sector")
    coords = _highest_coordinates(factors, basis)
    a = tuple(range(len(prefix), len(prefix)+len(left)))
    b = tuple(range(len(prefix)+len(left), len(factors)))
    source = _frame(base, a+b, factors, basis, coords, prefix)
    target = _frame(base, b+a, factors, basis, coords, prefix)
    return target.coordinates.T @ source.coordinates, source, target


def seeded_success(r):
    """Exact squared projection norm for the three square carriers."""
    return prod(Fraction(r+j-i, 2*r+j-i) for i in range(r) for j in range(r, 2*r))


def seeded_success_dense(r):
    """Use column realizations of all three carrier highest or lowest weights."""
    top, low = (1,)*r+(0,)*r, (0,)*r+(1,)*r
    factors = ((r, -1),)*(3*r)
    basis = _weight_basis(factors, (2*r,)*r+(r,)*r)
    col = basis.index((top,)*r + (low,)*r + (top,)*r)
    coords = _highest_coordinates(factors, basis)
    return coords[:, col] @ coords[:, col]


if __name__ == "__main__":
    for r in (1, 2, 4, 8, 16):
        print(f"r={r:2d}  seeded projection probability={float(seeded_success(r)):.7g}")
