"""Finite references for the moving kernel and its interaction-picture filter."""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import erfc


def comm(a, b):
    return a @ b - b @ a


def two_letter(s, h):
    """The two paths of merge-exit (20) in a fixed real gauge, s=1/k."""
    # Basis order is (+,low first),(+,high first),(-,low first),(-,high first).
    z = s / (1 + np.array([h+1, -h-1])*s)
    w = (1-(h+1)*s)*(h+2)/((1-s)*(2*h+2))
    e = np.sqrt([w, 1-w])
    off = np.sqrt(1-z**2)
    r = np.kron(np.diag(z), np.diag([1., -1.]))
    r += np.kron(np.diag(off), np.array([[0., 1.], [1., 0.]]))
    p1 = np.kron(np.eye(2)-np.outer(e, e), np.diag([0., 1.]))
    hamiltonian = p1 + r @ p1 @ r.T
    columns = []
    for sign in (1, -1):
        # The desired high-first amplitudes have to remain proportional to e.
        low = sign*e*np.sqrt((1+sign*z)/(1-sign*z))
        column = np.column_stack((low, e)).reshape(-1)
        columns.append(column/np.sqrt(column @ column))
    return r, hamiltonian, np.column_stack(columns)


@lru_cache
def nodes(cutoff, order):
    x, w = np.polynomial.legendre.leggauss(order)
    t = (x+1)*cutoff/2
    return t, w*cutoff/2*erfc(t/np.sqrt(2*cutoff))


def correction(hamiltonian, covariant, cutoff, order=72):
    """Evaluate (2) directly by real-time quadrature in a spectral basis."""
    times, weights = nodes(cutoff, order)
    values, vectors = np.linalg.eigh(hamiltonian)
    gap = np.subtract.outer(values, values)
    mult = -np.sin(gap[..., None]*times) @ weights
    return vectors @ (mult*(vectors.T @ covariant @ vectors)) @ vectors.T


def generators(s, h, cutoff):
    r, matrix, _ = two_letter(s, h)
    step = 1.e-18
    shifted = two_letter(s+1j*step, h)
    dr = shifted[0].imag/step
    dh = shifted[1].imag/step
    a = .5 * dr @ r.T
    a = (a - a.T)/2
    b = correction(matrix, dh-comm(a, matrix), cutoff)
    return a, b


def transport(h, k, cutoff=48, align_only=False):
    """Evolve the true two-letter initial frame, optionally omitting (2)."""
    start = two_letter(0., h)[2]

    def ode(s, state):
        a, b = generators(s, h, cutoff)
        gen = a if align_only else a+b
        return (gen @ state.reshape(start.shape)).reshape(-1)

    solution = solve_ivp(ode, (0., 1/k), start.ravel(), method='DOP853',
                         atol=3.e-12, rtol=3.e-11)
    assert solution.success
    return solution.y[:, -1].reshape(start.shape)


def interaction_terms(h0, v, d, t, order):
    """Return conjugated terms of (7) by solving the ordered integrals."""
    base = np.zeros((order+1, *d.shape), dtype=complex)
    base[0] = d

    def ode(time, state):
        z = expm(-1j*time*h0)
        vt = z @ v @ z.conj().T
        rhs = np.zeros_like(base)
        rhs[1:] = 1j*comm(vt, state.reshape(base.shape)[:-1])
        return rhs.ravel()

    solution = solve_ivp(ode, (0., t), base.ravel(), method='DOP853',
                         atol=2.e-14, rtol=2.e-13)
    assert solution.success
    u = expm(1j*t*h0)
    return u @ solution.y[:, -1].reshape(base.shape) @ u.conj().T
