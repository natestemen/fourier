"""Compare coupled KZ transport with intrinsic skew symmetry.

Everything here is dense for small checks. The proposed circuits operate
on word registers, with no dense simultaneous diagonalization.
"""
import numpy as np
from scipy.linalg import expm

from . import mark_continuation as mc, mark_transport as mt, merge_marked as mm
from . import square_recoupling as sr


def _external_phases(g, p, r, shifted):
    """Evaluate the product of marked edge phases on the joint H spectrum."""
    diag = np.zeros_like(shifted[0])
    for i, h in enumerate(shifted):
        d, u = np.linalg.eigh(h)
        angle = np.angle([mm.edge(g, (r,)*p, x-p) for x in np.rint(d)])
        diag += (u*angle) @ u.T
        for prev in shifted[:i]:
            d, u = np.linalg.eigh(h-prev)
            z = np.rint(d)
            diag += .5*(u*(mm.h(g, z-1)+mm.h(g, z+1)-2*mm.h(g, z))) @ u.T
    return expm(-1j*diag)


def transfer(p, r, t, g):
    """Map ordinary skew paths into the legal signed words at the other end."""
    a, d = mt.endpoints(p, r, t)
    data = mt.model(p, r, t)
    fiber = mc.fiber(p, r, data.paths, 0.)
    shifted = tuple((p+r)*op for op in fiber.shifted)
    rect = tuple(r+x for x in d)+(r,)*(2*(p-len(d)))
    rect += tuple(r-x for x in reversed(d) if x < r)
    frame = np.zeros((len(data.paths), len(data.top)), complex)
    for j, word in enumerate(sr.words(d, a)):
        shapes, contents = mc._prefixes(rect, word)
        frame[data.paths.index(tuple(contents)), j] = np.prod([
            mm.edge(g, old, y) for old, y in zip(shapes[:-1], contents, strict=True)])
    for i, h in enumerate(shifted):
        z = np.array([word[i]-r+p for word in data.paths])
        frame = mm.associator(g, -np.diag(z), h) @ frame
    outgoing = fiber.legal @ _external_phases(g, p, r, shifted) @ frame
    incoming = mc.skew_fork(d, a, g)
    return rect, outgoing @ incoming.conj().T


def incoming_ratio(p, r, a, d, theta, g):
    """The scalar multiplying the small skew fork, squared."""
    det = (r,)*p
    shifts = sum(mm.h(g,p+x) for x in mm.cells(d)+mm.cells(theta))
    shifts -= sum(mm.h(g,p+x) for x in mm.cells(a))
    word = tuple(i+1 for i, h in enumerate(theta) for _ in range(h))
    large, y = mc._prefixes(det, word)
    small, x = mc._prefixes((), word)
    val = np.prod([mm.edge(g, large[i], y[i])/mm.edge(g, small[i], x[i])
                   for i in range(len(word))])
    return mm.complement(g, p, r, d)*val**2*np.exp(2j*shifts)


def evacuation(rows, count=None):
    """Read the last count rows of evacuation by forward jeu de taquin."""
    tab = {(r, rows[:i].count(r)+1): i for i, r in enumerate(rows)}
    result = []
    for _ in range(len(rows) if count is None else count):
        i = j = 1
        while (i+1, j) in tab or (i, j+1) in tab:
            nbr = min(((i+1, j), (i, j+1)), key=lambda q: tab.get(q, len(rows)))
            tab[i, j] = tab[nbr]
            i, j = nbr
        del tab[i, j]
        result.append(i)
    return tuple(reversed(result))


def switched_boundary(p, r, d, rows):
    """Complement the missing-row switches, one mark at a time."""
    old = [[r]*v+list(d[v:]) for v in range(p+1)]
    for row in rows:
        h = row-1
        new = [x.copy() for x in old]
        for v in range(p+1):
            if v:
                while h and new[v-1][h-1] <= old[v][h]:
                    h -= 1
            new[v][h] += 1
        old = new
    return np.array(old)


def radial_check(p, r, theta, eta, g):
    """Compare predicted matched phases to a full independent radial evolution.

    Require each marked coupling to be multiplicity free. Squaring removes
    unknown signs from the real restriction embeddings for unequal types.
    """
    from .frame_geometric import radial
    def margin(type_):
        return tuple(r+x for x in type_)+(r,)*(p-len(type_))

    inputs, outputs, cross = sr.kernel(margin(theta), margin(eta), (r,)*p, (r,)*p)
    hit = np.array([sum(x.omega) for x in inputs])
    energy = np.array([sum(mm.cells(y.t)) for y in outputs])
    swaps = cross.T @ np.diag(energy) @ cross
    actual = cross @ radial(hit, g*swaps, high=max(120., 8*g*max(abs(energy))**2), order=24)
    predicted = np.zeros_like(actual)
    for j, entry in enumerate(inputs):
        a, b, _, d = entry[:4]
        t = margin(a)+b
        i = outputs.index(sr.Output(t, 0, 0))
        rect, mat = transfer(p, r, t, g)

        def phase(typ):
            isometry, = sr.subduction(d, typ, a)
            v = mat @ isometry[:, 0]
            return (v @ v)/np.vdot(v, v)/incoming_ratio(p, r, a, d, typ, g)

        value = mm.rectangle_pair(g, p, r, rect)/mm.complement(g, p, r, d)
        if theta == eta:
            sign = (-1)**(mm.parity(t)+mm.parity(a)+mm.parity(d))
            predicted[i, j] = sign*value*phase(theta)
        else:
            predicted[i, j] = value**2*phase(theta)*phase(eta)
    return (actual if theta == eta else actual**2), predicted
