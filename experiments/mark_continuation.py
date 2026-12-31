"""Dense checks for continuous height and skew fork transport.

These checks enumerate paths. The circuits in mark-continuation.md
use signed words and local matrix operations instead.
"""
from dataclasses import dataclass
from itertools import permutations
from math import inf, sqrt

import numpy as np

from . import mark_transport as mt, merge_marked as mm, square_recoupling as sr


@dataclass(frozen=True)
class Fiber:
    swaps: tuple
    shifted: tuple
    legal: np.ndarray


def fiber(p, r, paths, height_shift):
    """Signed paths keep their original names along the interpolation."""
    ell = p+r
    k = len(paths[0])
    size = len(paths)
    index = {w: i for i, w in enumerate(paths)}
    v = 1/(1+height_shift)
    w2 = ell/(ell+height_shift)
    signed = np.asarray(paths)-(r-p)
    generators = []
    for j in range(k-1):
        swap = np.zeros((size, size))
        for i, word in enumerate(paths):
            x, y = signed[i, j:j+2]
            a = 1/(y-x) if x*y > 0 else np.sign(y)*v/(2+(abs(y-x)-2)*v)
            swap[i, i] = a
            if abs(a) < 1:
                other = word[:j]+(word[j+1], word[j])+word[j+2:]
                swap[index[other], i] = sqrt(1-a*a)
        generators.append(swap)

    h = np.zeros((size, size))
    for i, word in enumerate(paths):
        x = signed[i, 0]
        a = np.sign(x)*(1-(1-abs(x)/ell)*w2)
        h[i, i] = (1+a)/2
        if abs(x) < ell:
            other = (2*(r-p)-word[0],)+word[1:]
            h[index[other], i] = sqrt(1-a*a)/2
    shifted = [h]
    for s in generators:
        shifted.append(s @ shifted[-1] @ s + (w2/ell)*s)
    legal = np.eye(size)
    for op in shifted:
        values, basis = np.linalg.eigh(op)
        high = basis[:, values > .5/(k+1)]
        legal = legal @ high @ high.T
    return Fiber(tuple(generators), tuple(shifted), legal)


def mesh(ell, steps):
    points = {inf, 0.}
    for i in range(1, steps):
        points.update((steps/i-1, ell*((steps/i)**2-1)))
    return sorted(points, reverse=True)


def transport(p, r, t, steps, *, average=True):
    """Apply the averaged polar between consecutive legal spaces."""
    data = mt.model(p, r, t)
    k = len(data.top[0])
    top = tuple(mt._swap(data.top, i) for i in range(k-1))
    frame = np.eye(len(data.paths))[:, [data.paths.index(w) for w in data.top]]
    floor = 1.
    for shift in mesh(p+r, steps)[1:]:
        f = fiber(p, r, data.paths, shift)
        block = np.zeros_like(frame)
        count = 0
        for perm in permutations(range(k)):
            term = frame
            order = list(range(k))
            for i, letter in enumerate(perm):
                j = order.index(letter)
                while j > i:
                    order[j-1], order[j] = order[j], order[j-1]
                    term = f.swaps[j-1] @ term @ top[j-1]
                    j -= 1
            block += term
            count += 1
            if not average:
                break
        block = f.legal @ block/count
        floor = min(floor, np.linalg.svd(block, compute_uv=False)[-1])
        frame = mt.polar(block)
    return frame, floor


def _prefixes(base, word):
    rows = list(base)
    contents = []
    shapes = [base]
    for i in word:
        if i > len(rows):
            rows.append(0)
        rows[i-1] += 1
        contents.append(rows[i-1]-i)
        shapes.append(tuple(rows))
    return shapes, contents


def intrinsic_jm(swaps, size):
    result = [np.zeros((size, size))]
    for s in swaps:
        result.append(s @ result[-1] @ s + s)
    return result


def skew_fork(base, end, g):
    """C (L times identity) C_q^* using the singleton KZ equation."""
    paths = sr.words(base, end)
    n = len(paths)
    swaps = sr.generators(base, end)
    jms = intrinsic_jm(swaps, n)
    sequences = [_prefixes(base, w) for w in paths]
    out = np.eye(n, dtype=complex)
    for j, jm in enumerate(jms[:sum(end)-sum(base)]):
        y = np.array([c[j] for _, c in sequences])
        left = np.array([mm.edge(g, s[j], c[j]) for s, c in sequences])
        # Evaluate the right phase on the joint ordinary JM spectrum.
        d, u = np.linalg.eigh(jm)
        angle = (u*mm.h(g, np.rint(d))) @ u.T
        for prev in jms[:j]:
            d, u = np.linalg.eigh(jm-prev)
            z = np.rint(d)
            angle += (u*(mm.h(g,z-1)+mm.h(g,z+1)-2*mm.h(g,z))) @ u.T
        d, u = np.linalg.eigh(angle)
        right_inv = (u*np.exp(-.5j*d)) @ u.T
        out = right_inv @ mm.associator(g, -np.diag(y), jm) @ (left[:, None]*out)
    return out


def hecke_on_ordinary(swap, gap, g):
    """Real Hecke action from the ordinary Young swap and axial-distance operator."""
    d, u = np.linalg.eigh(gap)
    d = np.rint(d)
    t = -np.pi*g
    a = np.sinh(t)*(1+1/np.tanh(t*d))
    off = abs(d) > 1
    scale = np.zeros_like(d)
    scale[off] = np.sqrt((1-(np.sinh(t)/np.sinh(t*d[off]))**2)/(1-d[off]**-2))
    return (u*a) @ u.T + (swap-(u*(1/d)) @ u.T) @ (u*scale) @ u.T


def skew_defects(base, end, g):
    """Compare the Hecke generators on the skew suffix vs the external marks."""
    paths = sr.words(base, end)
    c = np.asarray([_prefixes(base, w)[1] for w in paths])
    swaps = sr.generators(base, end)
    jms = intrinsic_jm(swaps, len(paths))
    rotation = skew_fork(base, end, g)
    errors = [np.linalg.norm(rotation.conj().T @ rotation-np.eye(len(paths)), 2)]
    for i, s in enumerate(swaps):
        left = hecke_on_ordinary(s, np.diag(c[:, i+1]-c[:, i]), g)
        right = hecke_on_ordinary(s, jms[i+1]-jms[i], g)
        errors.append(np.linalg.norm(rotation @ left-right @ rotation, 2))
    return errors
