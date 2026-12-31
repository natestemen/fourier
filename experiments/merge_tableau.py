"""Dense checks for low-content ports in a positive Pieri stream."""

import numpy as np

from . import merge_broad as mb, pieri_stream as ps


def _sqrt(matrix):
    eigs, basis = np.linalg.eigh(matrix)
    return (basis * np.sqrt(eigs)) @ basis.T


def factor(matrix, rows, cols, s=0.125):
    """Order high modes first. Factor a strict dilation into two low changes."""
    n = len(matrix)
    eye = np.eye(n)
    c = np.sqrt(1 - s*s)
    perm_rows = (*rows, *(i for i in range(n) if i not in rows))
    perm_cols = (*cols, *(i for i in range(n) if i not in cols))
    a = matrix[np.ix_(perm_rows, perm_cols)]
    full = np.block([[c*a, s*eye], [s*eye, -c*a.T]])
    x, y = len(cols), len(rows)
    g = full[:y, :x]
    left = _sqrt(np.eye(y) - g @ g.T)
    right = _sqrt(np.eye(x) - g.T @ g)
    panel = np.linalg.solve(left, full[:y, x:]).T
    basis, _ = np.linalg.qr(panel, mode="complete")
    v = np.eye(2*n)
    v[x:, x:] = np.column_stack([panel, basis[:, y:]])
    core = np.eye(2*n)
    core[:x+y, :x+y] = np.block([[g, left], [right, -g.T]])
    w = full @ v @ core.T
    return full, v, core, w


def low_count(word, cap):
    old = ()
    count = 0
    for letter in word:
        if letter:
            count += ps.add_content(old, letter) <= cap
            old = ps.add_row(old, letter)
    return count


def transfer(shape, stars, cap):
    """Return first-next transfer and endpoint counts for the entire tape."""
    layers, factors = mb.steps(shape, stars)
    dim = len(layers[0])
    identity = np.eye(dim)
    projections = [identity]
    for i in range(len(factors)):
        pre = [j for j, (old, _, tape) in enumerate(layers[i])
               if tape[0] and ps.add_content(old, tape[0]) <= cap]
        post = [j for j, (_, word, _) in enumerate(layers[i+1])
                if ps.add_content(mb.shapes(word[:-1]), word[-1]) <= cap]
        projections.extend([identity[pre], identity[post]])
    projections.append(identity)
    bounds = np.cumsum([0] + [len(p) for p in projections])
    links = np.zeros((bounds[-1], bounds[-1]))
    for i, projector in enumerate(projections[:-1]):
        remaining = projector.T
        for j in range(i+1, len(projections)):
            if j % 2 == 0:
                remaining = factors[j//2-1] @ remaining
            p = projections[j]
            links[bounds[j]:bounds[j+1], bounds[i]:bounds[i+1]] = p @ remaining
            remaining = remaining - p.T @ (p @ remaining)
    cols = np.array([low_count(tape, cap) for _, _, tape in layers[0]])
    rows = np.array([low_count(word, cap) for _, word, _ in layers[-1]])
    return links, rows, cols
