"""One spectator shift using partial matchings and ordinary endpoint swaps."""
from itertools import permutations
from math import factorial, sqrt

import numpy as np

from .merge_flow import rooks


def function(matrix, f):
    e, v = np.linalg.eigh(matrix)
    return (v*f(e)) @ v.T


def swaps(names, start, indices, turn):
    ids = {x: i for i, x in enumerate(names)}
    out = np.zeros((len(names),)*2)
    for j, name in enumerate(names):
        for i in indices:
            out[ids[turn(name, i, start)], j] += 1
    return out


def swap(word, i, j):
    v = list(word)
    v[i], v[j] = v[j], v[i]
    return tuple(v)


def diagonal(k, p, labels):
    n = len(labels[0])
    h = k-n
    z = p+h
    words = list(permutations(range(k)))
    ids = {x: j for j, x in enumerate(words)}
    jm = [swaps(words, i, range(i), swap) for i in range(k)]
    t = np.eye(len(words))
    for j in jm[n:]:
        t = t @ function(j, lambda x: 1-1/(z-x))
    c = np.eye(len(words))
    for j in jm[:n]:
        c = c @ function(j, lambda x: 1-1/(z-x)**2)
    result = z/p*np.eye(len(labels))
    for axis in (0, 1):
        v = np.zeros_like(result)
        w = np.zeros_like(result)
        for mask in {tuple(sorted(e[axis] for e in x)) for x in labels}:
            u = np.zeros((len(words), len(labels)))
            for j, x in enumerate(labels):
                if tuple(sorted(e[axis] for e in x)) != mask:
                    continue
                targets = tuple(e[1-axis] for e in sorted(x, key=lambda e: e[axis]))
                for holes in permutations(sorted(set(range(k))-set(targets))):
                    u[ids[targets+holes], j] = 1/sqrt(factorial(h))
            v += u.T @ t @ u
            w += u.T @ c @ u
        result = result @ v
        if axis == 0:
            result = result @ w
    return function(result, np.sqrt)


def off_diagonal(k, p, src, dst):
    h = k-len(src[0])
    states = [(x, i) for x in dst for i in range(len(x))]
    ids = {x: j for j, x in enumerate(states)}
    rows = {x: i for i, x in enumerate(dst)}
    cols = {x: j for j, x in enumerate(src)}
    add = np.zeros((len(states), len(src)))
    fold = np.zeros((len(dst), len(states)))
    jm = np.zeros((len(states),)*2)
    for a, (x, i) in enumerate(states):
        add[a, cols[x[:i]+x[i+1:]]] = 1
        fold[rows[x], a] = 1
        for j in range(len(x)):
            if i != j:
                y = list(x)
                y[i], y[j] = (x[i][0], x[j][1]), (x[j][0], x[i][1])
                jm[ids[tuple(y), i], a] += 1
    return fold @ function(jm, lambda x: 1/np.sqrt(p*(p+h-1-x)*(p+h-x))) @ add


def step(k, p):
    """R^T, whose polar transports p coordinates down to p-1."""
    names = rooks(k)
    sizes = np.array([len(x) for x in names])
    out = np.zeros((len(names),)*2)
    for n in range(k+1):
        src = [x for x in names if len(x) == n]
        out[np.ix_(sizes == n, sizes == n)] = diagonal(k, p, src)
        if n < k:
            dst = [x for x in names if len(x) == n+1]
            out[np.ix_(sizes == n+1, sizes == n)] = off_diagonal(k, p, src, dst)
    return out
