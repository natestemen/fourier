"""Numerical scattering in permutation coordinates and one rank-one channel.

Small dense references only. The ODE does not use Young Fourier matrices.
"""
from itertools import combinations, permutations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.special import gamma, loggamma

from . import hecke_barrier as hecke
from .streaming_induction import add_row, tableau_contents, tableaux


def edge_angle(shape, x, g):
    """Unwrapped phase of the full local star column."""
    added = tuple(hecke.branch_residues(shape, 0))
    removed = [shape[p-1]-p for p in hecke.removable_rows(shape)]
    return sum(loggamma(1+1j*g*(x-y)).imag for y in added) - sum(
        loggamma(1+1j*g*(x-p)).imag for p in removed
    )


def path_phase(path, g):
    shape = ()
    angle = 0.
    for row, x in zip(path, tableau_contents(path), strict=True):
        angle += edge_angle(shape, x, g)
        shape = add_row(shape, row)
    return np.exp(0.5j*angle)


def pair_phase(path, g):
    def h(z):
        return loggamma(1+1j*g*z).imag

    c = tableau_contents(path)
    angle = sum(h(x) for x in c)
    for x, y in combinations(c, 2):
        angle += h(y-x+1) + h(y-x-1) - 2*h(y-x)
    return np.exp(0.5j*angle)


def predicted(n, g):
    phases = [path_phase(p, g)*path_phase(q, g)
              for s in hecke.shapes(n) for p in tableaux(s) for q in tableaux(s)]
    return hecke.fourier(n, 0).T @ (np.array(phases)[:, None]*hecke.fourier(n, -np.pi*g))


def _solve(f, start, end, initial):
    def fun(u, vec):
        return f(u, vec.reshape(initial.shape)).ravel()

    sol = solve_ivp(fun, (start, end), initial.ravel().astype(complex),
                    method="DOP853", rtol=3e-12, atol=3e-13, t_eval=[end])
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1].reshape(initial.shape)


def radial(alpha, v, high=72., order=16, end=-27.):
    """Scattering for diag(alpha) + V/t with the resonant block of V diagonal.

    The high-time expansion handles degeneracies in the assignment cost.
    The returned matrix maps high reference amplitudes to low amplitudes.
    """
    alpha = np.asarray(alpha)
    delta = alpha[None, :] - alpha[:, None]
    same = delta == 0
    h = np.diag(v)
    assert np.allclose(same*v, np.diag(h))
    c = np.eye(len(v), dtype=complex)
    y = c.copy()
    for k in range(order):
        num = v@c - c*h + 1j*k*c
        c = np.divide(num, delta, out=np.zeros_like(c), where=~same)
        c[same] = ((v@c)/(h[None, :] - h[:, None] - 1j*(k+1)))[same]
        y += c / high**(k+1)
    y *= np.exp(-1j*(high*alpha+np.log(high)*h))
    low = _solve(lambda u, m: -1j*(v@m+np.exp(u)*alpha[:, None]*m), np.log(high), end, y)
    val, vec = eigh(v)
    return (vec * np.exp(1j*end*val)) @ vec.T @ low


def local(shape, g):
    """Rank-one local collision, computed in high-time eigenchannels."""
    add = hecke.branch_residues(shape, 0)
    x = np.array(tuple(add))
    r = np.sqrt(list(add.values()))
    rem = [shape[p-1]-p for p in hecke.removable_rows(shape)]
    cols = [r]
    for p in rem:
        z = r/(x-p)
        cols.append(z/np.linalg.norm(z))
    a = np.stack(cols, axis=1)
    signal = radial([1]+[0]*len(rem), g*a.T@(x[:, None]*a))
    return a @ signal


def predicted_local(shape, g):
    t = -np.pi*g
    add = hecke.branch_residues(shape, t)
    x = np.array(tuple(add))
    star = np.sqrt(list(add.values())) * np.exp(1j*np.array([edge_angle(shape, a, g) for a in x]))
    cols = [star]
    for row in hecke.removable_rows(shape):
        p = shape[row-1]-row
        previous = list(shape)
        previous[row-1] -= 1
        small = tuple(filter(bool, previous))
        old = np.sqrt(hecke.branch_residues(small, t)[p])*np.exp(1j*edge_angle(small, p, g))
        cols.append(star*np.sinh(t)*(1+1/np.tanh(t*(x-p)))/old)
    return np.stack(cols, axis=1)


def hypergeometric_local(shape, g):
    """Direct asymptotic coefficients, including the complex ratio (10)."""
    add = hecke.branch_residues(shape, 0)
    x_all = np.array(tuple(add))
    r = np.sqrt(list(add.values()))
    rem = np.array([shape[p-1]-p for p in hecke.removable_rows(shape)])
    rows = []
    for x, rx in zip(x_all, r, strict=True):
        y = x_all[x_all != x]
        star = rx*np.exp(np.pi*g*x/2)*np.prod(gamma(1-1j*g*(x-y)))
        star /= np.prod(gamma(1-1j*g*(x-rem)))
        row = [star]
        for p in rem:
            s = np.linalg.norm(r/(x_all-p))
            ratio = 1j*s*np.exp(-np.pi*g*(x-p/2))*gamma(1-1j*g*(x-p))/g
            ratio *= np.prod(gamma(1j*g*(rem[rem != p]-p)))
            ratio /= np.prod(gamma(1j*g*(y-p)))
            row.append(star*ratio)
        rows.append(row)
    return np.conj(rows)


def grid(n):
    group = tuple(permutations(range(n)))
    index = {p: i for i, p in enumerate(group)}
    swaps = {}
    for i, j in combinations(range(n), 2):
        right = np.zeros((len(group),)*2)
        left = np.zeros_like(right)
        for k, p in enumerate(group):
            right[index[hecke.swap(p, i, j)], k] = 1.
            a, b = sorted((p.index(i), p.index(j)))
            left[index[hecke.swap(p, a, b)], k] = 1.
        swaps[i, j] = left, right
    cost = np.array([sum(i*p[i] for i in range(n)) for p in group])
    return cost, swaps


def scattering(n, g):
    """Uniform radial pulse followed by two homogeneous KZ transports."""
    alpha, swaps = grid(n)
    y = radial(alpha, g*sum(r for _, r in swaps.values()))
    # x_i(u) = exp(i*u)/(exp(u)-1), i an integer site index starting at 0.
    # Differences tend to i-j at u=0. The large-u generator has integer slopes.
    def velocity(u, i, j):
        d = j-i
        if abs(u*d) < 1e-4:
            return (i+j-1)/2 + (d*d-1)*u/12
        return j-1 + d/np.expm1(d*u) - 1/np.expm1(u)

    def kz(u, m):
        gen = sum(velocity(u, i, j)*(l+r) for (i, j), (l, r) in swaps.items())
        return -1j*g*(gen @ m)

    u = 30.
    end = _solve(kz, 0., u, y)
    gen = sum((j-1)*(l+r) for (_, j), (l, r) in swaps.items())
    val, vec = eigh(gen)
    return (vec*np.exp(1j*g*u*val)) @ vec.T @ end
