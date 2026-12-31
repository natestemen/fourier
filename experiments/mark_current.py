"""Dense verification of the open-path current and angular contact formulas."""
from collections import defaultdict
from itertools import permutations, product
from math import sqrt

import numpy as np


def orbit(g, m):
    """Follow paths from marks, leaving an unordered set of ordinary cycles."""
    remaining = set(range(m))
    lengths, dest = [], []
    for i in range(m, len(g)):
        x, count = g[i], 0
        while x < m:
            remaining.remove(x)
            count += 1
            x = g[x]
        lengths.append(count)
        dest.append(x-m)
    closed = [0]*m
    while remaining:
        start = remaining.pop()
        x, count = g[start], 1
        while x != start:
            remaining.remove(x)
            count += 1
            x = g[x]
        closed[count-1] += 1
    return tuple(lengths), tuple(dest), tuple(closed)


def orbits(m, k):
    groups = defaultdict(list)
    for g in permutations(range(m+k)):
        groups[orbit(g, m)].append(g)
    return groups


def inverse(st):
    lengths, dest, closed = st
    inv = tuple(np.argsort(dest))
    return tuple(lengths[i] for i in inv), inv, closed


def swap(p, i, j):
    x = list(p)
    x[i], x[j] = x[j], x[i]
    return tuple(x)


def physical(groups, m, i, left=False):
    """Compress direct right or left multiplication on permutation basis states."""
    pos = {st: a for a, st in enumerate(groups)}
    matrix = np.zeros((len(pos), len(pos)))
    for st, col in pos.items():
        for g in groups[st]:
            for j in range(m+i):
                h = swap(g, g.index(j), g.index(m+i)) if left else swap(g, j, m+i)
                new = orbit(h, m)
                matrix[pos[new], col] += 1/sqrt(len(groups[st])*len(groups[new]))
    return matrix


def current(groups, i, correction=None):
    """One right operator, or only its oriented excess over the contact lift."""
    pos = {st: a for a, st in enumerate(groups)}
    matrix = np.zeros((len(pos), len(pos)))
    for (lengths, p, closed), col in pos.items():
        if correction is None:
            for r, size in enumerate(closed, 1):
                for sign, weight in ((1, size), (-1, size+1)):
                    if weight and lengths[i]+sign*r >= 0:
                        a, b = list(lengths), list(closed)
                        a[i] += sign*r
                        b[r-1] -= sign
                        matrix[pos[tuple(a), p, tuple(b)], col] += sqrt(r*weight)
        for j in range(len(p)):
            if j == i or (correction is not None and j < i):
                continue
            scale = 1 if correction is None else correction[i]-correction[j]
            for q in range(int(j > i), lengths[j]+1):
                a = list(lengths)
                a[i], a[j] = lengths[j]-q, lengths[i]+q
                matrix[pos[tuple(a), swap(p, i, j), closed], col] += scale
    return matrix


def angular(groups, u, v, d):
    """Compress (3) by summing every cyclic Fourier frequency explicitly."""
    k = len(u)
    m = len(next(iter(groups))[2])
    h = np.array(list(product(range(d), repeat=k)))
    z = np.exp(2j*np.pi*h/d)
    phases = np.exp(2j*np.pi*h @ np.array([x[0] for x in groups]).T/d)/sqrt(len(h))
    pos = {st: a for a, st in enumerate(groups)}
    result = np.zeros((len(pos), len(pos)), complex)
    blocks = defaultdict(list)
    for st, row in pos.items():
        blocks[st[1:]].append(row)
    for (_, p, closed), col in pos.items():
        def add(rows, values):
            if rows:
                result[rows, col] += phases[:, rows].conj().T @ (phases[:, col]*values)

        for i in range(k):
            for j in range(i):
                weight = u[i]+v[max(p[i], p[j])]
                add(blocks[swap(p, i, j), closed], d*weight*(h[:, i] == h[:, j]))
        for r in range(1, m+1):
            coeff = sqrt(r)*((z**r) @ (u+v[list(p)]))
            for sign, weight in ((1, closed[r-1]), (-1, closed[r-1]+1)):
                if weight:
                    b = list(closed)
                    b[r-1] -= sign
                    add(blocks[p, tuple(b)], sqrt(weight)*(coeff if sign > 0 else coeff.conj()))
    return result


def tagged_coefficient(m, i, j, d, u):
    """Explicitly average the four ordered bit choices and both sine sums."""
    size = 1 << (4*(m+len(u))-1).bit_length()
    h = np.arange(1, size//2, 2)
    angle = 2*np.pi*h/size
    sine = 4/size/np.tan(angle/2)
    accum = np.zeros((len(h), len(h)), complex)
    for a, b in product(range(2), repeat=2):
        for sign in (1, -1):
            argument = angle[:, None]*d+sign*angle[None, :]*(i-j)
            accum += (sign/4)*np.exp(1j*(b-a)*argument)
    oriented = sine @ accum @ sine
    equality = abs(np.exp(2j*np.pi*d*np.arange(size)/size).mean())**2
    return (u[i]+u[j]+(u[j]-u[i])*(oriented+equality))/2
