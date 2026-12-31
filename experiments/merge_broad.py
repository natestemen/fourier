"""Sparse-event compression of a horizontal Pieri stream. Dense reference only."""
from math import prod

import numpy as np

from . import pieri_stream as ps


def shapes(word):
    current = ()
    for letter in word:
        current = ps.add_row(current, letter)
    return current


def idle(old, emitted):
    """Top-row probability from the uncanceled interlacing roots."""
    top = emitted[0] if emitted else 0
    return prod((top-row+i)/(top+i-(emitted[i] if i < len(emitted) else 0))
                for i, row in enumerate(old, 1))


def emit(old, prefix, tape):
    outer = shapes(prefix)
    for new, _, row, factor in ps.step(old, outer, tape[0], 1):
        yield (new, prefix+(row,), tape[1:]), factor


def steps(eta, k):
    inputs, outputs = ps.bases(eta, k, 1)
    n = sum(eta)+k
    basis = []
    for subset, word in inputs:
        it = iter(word)
        tape = tuple(0 if i in subset else next(it) for i in range(1,n+1))
        basis.append(((), (), tape))
    layers = [basis]
    factors = []
    for i in range(n):
        basis = sorted({state for x in layers[-1] for state, _ in emit(*x)})
        if i == n-1:
            basis = [(eta, q, ()) for _, q in outputs]
        idx = {state:j for j,state in enumerate(basis)}
        op = np.zeros((len(basis), len(layers[-1])))
        for j, x in enumerate(layers[-1]):
            for state, value in emit(*x):
                op[idx[state],j] += value
        factors.append(op)
        layers.append(basis)
    return layers, factors


def ports(eta, k):
    """Connect rare-letter observations separated by literal idle steps."""
    layers, factors = steps(eta, k)
    dim = len(layers[0])
    ident = np.eye(dim)
    projections = [ident]
    prefixes = [ident]
    for i, matrix in enumerate(factors):
        pre = [j for j,state in enumerate(layers[i]) if state[2][0]]
        post = [j for j,state in enumerate(layers[i+1]) if state[1][-1] != 1]
        projections.extend([ident[pre], ident[post]])
        prefixes.append(prefixes[-1])
        prefixes.append(matrix @ prefixes[-1])
    projections.append(ident)
    prefixes.append(prefixes[-1])
    offsets = np.cumsum([0]+[len(p) for p in projections])
    slices = [slice(i,j) for i,j in zip(offsets, offsets[1:])]
    links = np.zeros((offsets[-1], offsets[-1]))
    for i, p in enumerate(projections[:-1]):
        v = p.T
        for j in range(i+1, len(projections)):
            if j % 2 == 0:
                v = factors[j//2-1] @ v
            q = projections[j]
            links[slices[j],slices[i]] = q @ v
            v = v-q.T @ (q @ v)
    obs = np.vstack([p @ w for p,w in zip(projections,prefixes,strict=True)])
    chronological = np.concatenate([np.full(len(p),i) for i,p in enumerate(projections)])
    return links, obs, chronological, dim


def dense_line(a, b, q):
    """Positive line in shape (a+b-q,q) fixed by S_a times S_b."""
    target = (a+b-q,q) if q else (a+b,)
    prefix = (a,) if a else ()
    paths = ps.strip_paths(prefix,b,1)
    basis = {word:j for j,word in enumerate(ps.tableaux(target))}
    result = np.zeros(len(basis))
    for end, words, contents in paths:
        if end == target:
            result[basis[(1,)*a+words]] = ps.skew_weight(contents,1)
    return result
