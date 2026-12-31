"""Finite checks and prefix sums for the marks-last gap construction.

The group sum in the test is a small diagnostic. It does not implement the
conditional Fourier oracle. Permutations here use one-based images.
"""

from math import exp, prod, sqrt


def compose(p, q):
    return tuple(p[x-1] for x in q)


def inverse(p):
    return tuple(p.index(i+1)+1 for i in range(len(p)))


def adjacent_pairs(t, m):
    start = 2*t-m
    return tuple(range(1, start+1)) + tuple(start+(i ^ 1)+1 for i in range(2*m))


def marked_input(g, u, v):
    """Map true and active auxiliary marks to their interleaved positions."""
    m, t = len(g), len(u)
    assert len(v) == t and m <= t
    ordinary = tuple(range(1, t+1))
    aux = tuple(range(t+1, 2*t-m+1)) + tuple(2*t-m+1+2*i for i in range(m))
    data = tuple(2*t-m+2+2*i for i in range(m))
    images = {}
    for i in range(t):
        images[ordinary[i]] = aux[v[i]-1]
        if i < t-m:
            images[aux[i]] = u[i]
        else:
            k = i-(t-m)
            images[aux[i]] = data[g[k]-1]
            images[data[k]] = u[i]
    return tuple(images[i+1] for i in range(2*t+m))


def join_paths(top, low):
    m = len(low)
    return top[:-m] + tuple(row for a, b in zip(top[-m:], low) for row in (a, b+2))


def hook_mass(sigma, mu):
    result = 1
    for i, width in enumerate(sigma):
        for c in range(1, mu[0]+1):
            hook = width-c+2-i
            result *= hook / (hook + sum(x >= c for x in mu))
    return result


def exact_weight(a, b):
    return prod(sqrt(1-1/(x-y)**2) for i, x in enumerate(a) for y in b[:i])


def prefix_weight(a, b, degree):
    """Compute the truncated product in O(len(a) * degree) summands."""
    log_product = 0.
    for d in range(1, degree+1):
        prefix = 0
        for x, y in zip(a, b):
            log_product += prefix/(d*x**d)
            prefix += 2*y**d - (y-1)**d - (y+1)**d
    return exp(log_product/2)
