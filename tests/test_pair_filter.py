"""The accessible two-color support and its complement on exact raising prefixes."""
from itertools import combinations

import pytest

from experiments.triangular_gauge import add, determinant, norm2, odd


def even(vector, a, b):
    out = {}
    for (word, spin), value in vector.items():
        for i, c in enumerate(word):
            if c == b:
                key = word[:i]+(a,)+word[i+1:], spin
                out[key] = out.get(key, 0) + value
    return {k: x for k, x in out.items() if abs(x) > 1e-10}


@pytest.mark.parametrize("p,q", [(2, 3), (3, 3), (3, 4)])
def test_kernel_loss(p, q):
    v = add(determinant(p, q), determinant(p, q, 1), 1j)
    for a, b in combinations(range(p), 2):
        s, t = q+b-2*a-1, q-a
        h = s-t
        lam = (s+t)*(h+1)/(h+2)
        w = odd(v, a, b)
        cw = add(odd(w, a, a), odd(w, b, b), -1)
        adjoint = add(odd(w, b, a), even(cw, b, a), -1/(h+2))
        kernel = add(v, adjoint, -1/lam)
        assert not even(v, a, b)
        assert not even(kernel, a, b)
        assert not odd(kernel, a, b)
        assert norm2(add(odd(adjoint, a, b), w, -lam)) < 1e-16*norm2(v)
        loss = norm2(kernel)/norm2(v)
        assert loss == pytest.approx(h*(t-1)/((s+t)*(h+1)))
        if p == 3 and q == 3 and (a, b) == (0, 2):
            assert loss == pytest.approx(1/7)
        v = w
