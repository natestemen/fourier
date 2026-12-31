"""Squared fork phases for two growing horizontal margins and two rectangles.

The local recurrences use shape labels only. The independent full radial
integration and the all-predecessor checks are for small examples.
"""
from functools import lru_cache

import numpy as np

from . import merge_marked as mm, square_recoupling as sr, strip_gram as sg
from .frame_geometric import radial


def incoming_spectra(d, nu):
    """Retain strict interlacings only, with both shapes padded to p."""
    y = [v-i for i, v in enumerate(nu) if i == 0 or v < d[i-1]]
    z = [v-i-1 for i, v in enumerate(d) if i+1 == len(d) or v > nu[i+1]]
    return y, z


def incoming(g, p, r, a, d, reverse=False):
    """Square for (a, D(d)) to H_k, adding a/d one row at a time."""
    a, d = sg._padded(a, p), sg._padded(d, p)
    nu = list(d)
    value = mm.complement(g, p, r, d)
    j = 0
    for i in (reversed(range(p)) if reverse else range(p)):
        while nu[i] < a[i]:
            y, z = incoming_spectra(d, nu)
            t = nu[i]-i
            angle = mm.connection_angle(g, p+j, y, z, t)
            ratio = mm.edge(g, sg.marked(p, r, j), r+j)/mm.edge(g, nu, t)
            value *= (np.exp(1j*angle)*ratio)**2
            nu[i] += 1
            j += 1
    return value


def residues(p, r, t):
    """True predecessor rows, D, E and w in the positive-overlap basis."""
    j = sum(t)-2*p*r
    weights = sg.branches(p, r, t)
    rows = tuple(weights)
    w = np.sqrt(np.array(list(weights.values()), dtype=float))
    z = np.array([t[i]-i-.5-r+p for i in rows])
    a, b = (p+r-1)/2, (p+r)/2
    e = (np.diag(z*z+a*a-b*b)+j*(2*a+j)*np.outer(w, w))/(z[:, None]+z)
    return rows, z, e, w


@lru_cache(maxsize=512)
def outgoing_row(g, p, r, t):
    """One row of the KZ connection between ordinary coupling bases."""
    rows, z, e, w = residues(p, r, t)
    f = w @ mm.associator(g, -np.diag(z), e)
    return tuple(zip(rows, f, strict=True))


def outgoing_step(g, p, r, t, row, f):
    """One branch and its unit phase ratio, assuming a nonzero entry."""
    j = sum(t)-2*p*r
    u = sg.remove(t, row)
    ratio = mm.edge(g, u, t[row]-row-1)/mm.edge(g, sg.marked(p, r, j-1), r+j-1)
    return u, (ratio*f/abs(f))**2


@lru_cache(maxsize=512)
def outgoing(g, p, r, t):
    """Square for H_k times A to t by a single large entry per level."""
    value = 1.
    while sum(t) > 2*p*r:
        row, f = max(outgoing_row(g, p, r, t), key=lambda pair: abs(pair[1]))
        t, factor = outgoing_step(g, p, r, t, row, f)
        value *= factor
    return value*mm.rectangle_pair(g, p, r, t)


def compare(g, p, r, k):
    """Remove the proposed gauges from XJ and build its crystal target.

    Return the real Hecke crossed matrix (up to integration errors) and
    its signed permutation limit in the same coordinates.
    """
    h, rect = sg.marked(p, r, k), (r,)*p
    inputs, outputs, cross = sr.kernel(h, h, rect, rect)
    hit = np.array([sum(x.omega) for x in inputs])
    energies = np.array([sum(mm.cells(y.t)) for y in outputs])
    swaps = cross.T @ np.diag(energies) @ cross
    op = radial(hit, g*swaps, high=max(120., 8.*g*np.max(abs(energies))**2), order=24)
    data = cross @ op
    target = np.zeros_like(cross)
    indices = {y.t: i for i, y in enumerate(outputs)}
    for col, (a, b, _, d, *_) in enumerate(inputs):
        t = tuple(r+v for v in sg._padded(a, p))+b
        target[indices[t], col] = (-1)**(mm.parity(t)+mm.parity(a)+mm.parity(d))
        data[:, col] *= incoming(g, p, r, a, d)*mm.complement(g, p, r, d)
    for row, y in enumerate(outputs):
        data[row] /= outgoing(g, p, r, y.t)
    return data, target
