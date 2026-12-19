"""Full-space checks of spectator degrees and the three-cycle obstruction."""
from collections import Counter
from itertools import permutations, product
from math import factorial, prod, sqrt

import numpy as np
import pytest

from experiments.rectangle_spin import mode_data, rectangle_system
from experiments.spin_phase import blade, gamma, spin_lifts
from experiments.square_spin import frequencies, mirror
from experiments.strip_lift import representation


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


@pytest.mark.parametrize("r", [1, 2, 3])
def test_odd_cycle_alternation_exhausts_regular_norm_on_hook(r):
    s = 2*r+1
    hook = (r+1,)+(1,)*r
    total = 0
    for tail in permutations(range(2, s+1)):
        path = (1,)+tail
        cycle = [0]*s
        for a, b in zip(path, path[1:]+(1,), strict=True):
            cycle[a-1] = b
        sign = (-1)**sum(x > y for i, x in enumerate(tail) for y in tail[i+1:])
        total = total + sign*representation(hook, tuple(cycle))
    # This single matrix block, with regular multiplicity, accounts for
    # the complete Hilbert-Schmidt norm of the group-algebra element.
    close(len(total)*np.linalg.norm(total, "fro")**2/(factorial(s)*factorial(s-1)), 1)


@pytest.mark.parametrize("p", [2, 4, 6, 8])
@pytest.mark.parametrize("c", [0, 1, 5])
def test_polynomial_degree_and_leading_coefficient(p, c):
    q = p+c
    b, _, v = mode_data(p, c)[:3] if c else frequencies(p)
    values = b @ v
    lengths = list(range(c+1, c+2*p, 2))
    a = np.array([x*(x-1)/2 for x in lengths])
    mass = np.array([x*prod((x-1-y)*(x+y)/((x-y)*(x-1+y))
                           for y in lengths if x != y) for x in lengths])
    # Build orthogonal polynomials by Gram-Schmidt on scaled powers.
    # Column r has leading coefficient in variable a given by the
    # reciprocal of R_rr and the scale to power r.
    vandermonde = np.vander(a/a.max(), p, increasing=True)
    qmat, triangular = np.linalg.qr(np.sqrt(mass)[:, None]*vandermonde)
    polynomial_basis = np.empty((p, p))
    for r in range(p):
        s = 2*r+1
        coeff = sqrt(s/(p*q*prod((p*p-k*k)*(q*q-k*k) for k in range(1, r+1))))
        expected = sqrt(s)/abs(triangular[r, r])/a.max()**r
        np.testing.assert_allclose(expected/(2**r*coeff), 1, atol=2e-9, rtol=0)
        weighted = np.sqrt(mass)*values[:, r]/sqrt(s)
        close(abs(qmat[:, r] @ weighted), 1)
        polynomial_basis[:, r] = weighted*np.sign((qmat[:, r] @ weighted)*triangular[r, r])
    j = np.zeros((p, p))
    j[0, 0] = (p*q-1+c*c)/2
    for r in range(1, p):
        j[r, r] = p*q+c*c/2-r*(r+1)-.5
        j[r, r-1] = j[r-1, r] = sqrt((p*p-r*r)*(q*q-r*r))/2
    close(polynomial_basis.T @ np.diag(a) @ polynomial_basis, j)


@pytest.mark.parametrize("c", [0, 1])
def test_full_degrees_and_cubic_commutator(c):
    if c:
        _, ts, e, d = rectangle_system()
        b, _, directions, _ = mode_data(2, c)
    else:
        d, ts = mirror()
        e = np.eye(len(d[0]))
        b, _, directions = frequencies(2)
    m = len(d)
    a = gamma(m)
    # Choose positive leading coefficients for the constant and linear modes.
    f = b @ directions
    directions *= np.sign([f[0, 0], f[1, 1]-f[0, 1]])
    modes = np.einsum("ji,jab->iab", directions, gamma(2))
    w = tuple(np.kron(np.eye(len(e)//2), axis) for axis in modes)
    for mask in range(4):
        op = blade(w, mask)
        s = (mask & 1) + 3*(mask >> 1)
        close(sum(axis @ op @ axis for axis in d), (-1)**s*(m-2*s)*op)

    uniform = e @ sum(d)/sqrt(m)
    close(w[0], uniform)
    turn = parity = np.eye(len(a[0])*len(e))
    for x, y in zip(a, d, strict=True):
        pair = np.kron(x.conj(), y)
        turn = (turn + 1j*pair @ turn)/sqrt(2)
        parity = pair @ parity
    turn = (turn + 1j*(-1)**(m//2)*parity @ turn)/sqrt(2)

    def moved(op):
        return turn @ np.kron(np.eye(len(a[0])), op) @ turn.conj().T

    close(moved(w[0]), np.kron(sum(a).conj()/sqrt(m), e))
    x, y = np.kron(np.eye(len(a[0])), w[1]), moved(w[1])
    close(np.linalg.norm(x @ y - y @ x, "fro")**2 / len(x),
          18*(m-4)/((m-1)**2-c**2))

    # Reconstruct the cubic sum, including the orientation involution.
    z = [s @ t for s, t in zip(spin_lifts(d), ts, strict=True)]

    def swap(r, s):
        v = np.eye(len(e))
        for h in range(r+1, s):
            v = v @ z[h]
        return v.conj().T @ z[r] @ v

    cubic = np.zeros_like(e, dtype=complex)
    for i in range(m):
        for j in range(i+1, m):
            for k in range(j+1, m):
                cycle = swap(i, j) @ swap(j, k)
                cubic += d[i] @ d[j] @ d[k] @ (cycle-cycle.conj().T)
    cubic *= sqrt(3/(m*((m-1)**2-c*c)))
    close(cubic, -e @ w[1])
    for axis in (*d, *z):
        close(e @ axis, axis @ e)


def test_three_cycle_trace_identities():
    def cycle(indices, sign):
        perm = list(range(5))
        for i, x in enumerate(indices):
            perm[x] = indices[(i+sign) % 3]
        return perm

    def cycle_type(perm):
        remaining = set(range(5))
        lengths = []
        while remaining:
            x = remaining.pop()
            j = perm[x]
            length = 1
            while x != j:
                remaining.remove(j)
                j = perm[j]
                length += 1
            if length > 1:
                lengths.append(length)
        return tuple(sorted(lengths))

    a = (0, 1, 2)
    for b, expected in [
        ((0, 1, 3), {(): 4, (2, 2): -4}),
        ((0, 3, 4), {(): 8, (2, 2): 16, (3,): -24}),
    ]:
        terms = Counter()
        for word, factor in [((a, a, b, b), 2), ((a, b, a, b), -2)]:
            for signs in product((1, -1), repeat=4):
                perm = list(range(5))
                coeff = factor
                for triple, sign in zip(word, signs, strict=True):
                    perm = [perm[i] for i in cycle(triple, sign)]
                    coeff *= sign
                terms[cycle_type(perm)] += coeff
        assert terms == Counter(expected)
