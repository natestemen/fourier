"""Solve the order-doubling moments and emit a compressed word of signed pulses.

A pulse (sign, a, n) means V(a*t)^(sign*n) in matrix product order.
The large repeat count in the existence proof is never expanded here.
"""
from math import comb

from mpmath import mp


def _moments(n, m):
    """Exact power sums on 0, ..., n-1, then divide by n**l."""
    sums = []
    for ell in range(m+1):
        lower = sum(comb(ell+1, j)*s for j, s in enumerate(sums))
        sums.append((n**(ell+1)-lower)//(ell+1))
    return [mp.mpf(s)/n**ell for ell, s in enumerate(sums)]


def _root(x, d):
    return x if d == 1 else mp.sqrt(x)


def double_order(b, d, q, digits=40, *, rescale=False):
    """Use a fixed Jacobian. Small experimental q can fail to converge.

    With rescale=True keep one baseline pulse and rescale all durations
    as in Section 3. This trades a larger excursion for a shorter word.
    """
    if b < 3 or d not in (1, 2) or q < 2:
        raise ValueError("Need order >= 3, target degree 1 or 2 and q >= 2")
    with mp.workdps(digits+12*b+(2*b+1)*q.bit_length()):
        m = b//d
        u = [mp.mpf(b+i)/(2*b) for i in range(b+1)]
        xi = [mp.mpf(s)/m for s in range(m+1)]
        powers = range(b+1, 2*b+2)
        left = mp.matrix([[j*a**(j-1) for a in u] for j in powers])**-1
        right = mp.matrix([[x**ell for ell in range(m+1)] for x in xi])**-1
        repeats = 1 if rescale else q**d
        moments = _moments(repeats, m)
        base = mp.matrix([[s/mp.mpf(q)**j for s in moments] for j in powers])
        delta = mp.matrix(b+1, m+1)
        for _ in range(4*digits+100):
            residual = base.copy()
            pulses = [(1, mp.mpf(1)/q, repeats)]
            for i, a in enumerate(u):
                for s, x in enumerate(xi):
                    h = a+delta[i, s]
                    diff = h**d-a**d
                    sign = 1 if diff >= 0 else -1
                    v = _root(abs(diff), d)
                    y = x+min(h**d, a**d)
                    c = _root(x, d)
                    pulses.extend([(-1, c, 1), (-1, a, 1), (-sign, v, 1),
                                   (1, h, 1), (1, c, 1)])
                    for z, j in enumerate(powers):
                        change = h**j-a**j
                        small = sign*v**j
                        for ell in range(m+1):
                            residual[z, ell] += change*x**ell-small*y**ell
            step = left*residual*right
            if mp.norm(step, mp.inf) < mp.norm(base, mp.inf)*mp.power(10, -digits):
                if rescale:
                    return [(sign, q*a, n) for sign, a, n in pulses]
                return pulses
            delta -= step
            if mp.norm(delta, mp.inf) > mp.mpf("0.5"):
                break
        raise ArithmeticError("Iteration failed, try a larger q")
