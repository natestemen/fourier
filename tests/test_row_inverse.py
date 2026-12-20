"""Sparse colored-word checks of the joint one-lowering inverse.

Indices start at zero. A column is a tuple of sparse wavefunctions in
(even 1..r, odd 1..r) order. The test builds both the original lowering
map and an independent block Gram from the color generators.
"""
from itertools import permutations
from math import prod

import pytest

from experiments.triangular_gauge import add, determinant, norm2, odd


def even(vector, a, b):
    result = {}
    for (w, spin), z in vector.items():
        for k, color in enumerate(w):
            if color == b:
                key = (w[:k]+(a,)+w[k+1:], spin)
                result[key] = result.get(key, 0) + z
    return {k: z for k, z in result.items() if z}


def plus(x, y, c=1):
    return [add(a, b, c) for a, b in zip(x, y, strict=True)]


def scale(x, c):
    return [{k: c*z for k, z in a.items()} for a in x]


def norm_sq(x):
    return sum(map(norm2, x))


def raises(v, r):
    return [op(v, 0, i+1) for op in (even, odd) for i in range(r)]


def lower(x):
    r = len(x)//2
    v = {}
    for i in range(r):
        v = add(v, even(x[i], i+1, 0))
        v = add(v, odd(x[r+i], i+1, 0))
    return v


def x_block(x):
    """Block X with R = (s+1) I - X."""
    r = len(x)//2
    out = [{} for _ in x]
    for i in range(r):
        out[i] = add({}, odd(x[r+i], 0, 0), -1)
        out[r+i] = add({}, odd(x[i], 0, 0), -1)
        for j in range(r):
            out[i] = add(out[i], even(x[j], j+1, i+1))
            out[i] = add(out[i], odd(x[r+j], j+1, i+1))
            out[r+i] = add(out[r+i], odd(x[j], j+1, i+1))
            out[r+i] = add(out[r+i], even(x[r+j], j+1, i+1), -1)
    return out


def gram(x, s):
    return plus(scale(x, s+1), x_block(x), -1)


def inverse_on_top(x, s, check=True):
    """Use only the predicted squared spectrum, no measured eigenvalues."""
    r = len(x)//2
    lam = [s+1+(s-1-2*i)*(s-2*i) for i in range(r)]
    # Interpolate 1/((s+1)^2-X^2) on the predicted nodes.
    powers = [x]
    for _ in range(r):
        powers.append(x_block(x_block(powers[-1])))
    result = [{} for _ in x]
    for i, z in enumerate(lam):
        coeff = [1]
        for j, t in enumerate(lam):
            if j != i:
                coeff = [a-t*b for a, b in zip([0]+coeff, coeff+[0], strict=True)]
        y = [{} for _ in x]
        for k, c in enumerate(coeff):
            y = plus(y, powers[k], c)
        factor = prod(z-t for t in lam if t != z)
        if check:
            residual = plus(x_block(x_block(y)), y, -z)
            assert norm_sq(residual) < 1.e-20*norm_sq(x)
        result = plus(result, y, 1/(factor*((s+1)**2-z)))
    return plus(scale(result, s+1), x_block(result))


def seed(p, q):
    """Entangle different determinant tensors with idle spin and reference bits."""
    a = determinant(p, q)
    # Change the column decomposition in the second summand. Swap equal
    # column offsets in different groups and flip an inactive occupation bit.
    b = {(w[p:p+1]+w[1:p]+w[:1]+w[p+1:], spin): z
         for (w, spin), z in determinant(p, q, (1 << (p*q+1)) | 3).items()}
    return add(a, b, 2j)


@pytest.mark.parametrize("p,q", [(2, 2), (2, 4), (3, 3)])
def test_joint_row_inverse(p, q):
    r, s = p-1, q+p-2
    for order in permutations(range(1, p)):
        v = seed(p, q)
        for j in order[:-1]:
            v = odd(v, 0, j)
        w = odd(v, 0, order[-1])
        assert norm2(w) == pytest.approx(s*norm2(v))
        assert norm_sq(raises(w, r)) == 0
        x = [{} for _ in range(2*r)]
        x[r+order[-1]-1] = w
        assert norm_sq(plus(raises(v, r), x, -1)) == 0
        assert norm_sq(plus(raises(lower(x), r), gram(x, s), -1)) == 0
        y = inverse_on_top(x, s)
        assert norm_sq(plus(gram(y, s), x, -1)) <= 1.e-18*norm_sq(x)
        assert norm2(add(lower(y), v, -1)) <= 1.e-18*norm2(v)
