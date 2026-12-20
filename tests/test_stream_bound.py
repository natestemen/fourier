"""Prefix interfaces and actual occupation weights in the compact carry."""
from itertools import combinations
from math import comb, sqrt

import numpy as np
import pytest

from experiments.mixed_spin import shifted_words
from experiments.shifted_readout import Highest, leading_squared, words


@pytest.mark.parametrize("nu", [(2, 1), (3, 1), (4, 1), (3, 2, 1)])
def test_birth_bits_from_explicit_blades(nu):
    """Directly read out the last-site blade bit of each even Cartan term."""
    n = sum(nu)
    v = len(nu)-1
    old = nu[:-1]+(0,)
    paths = shifted_words(nu)
    model = Highest(n)
    frames = {path: model.frame(nu, path).reshape(-1, model.d, model.d)
              for path in paths}
    last = np.array([word[-1] for word in words(nu)])
    z = model.axes[n-1]
    c2 = leading_squared(old, v)
    born = [path for path in paths if path[-1][0] == v]
    assert n*len(born)*c2 == pytest.approx(len(paths))
    assert model.d > 0

    def partial(path, color):
        return frames[path][last == color].reshape(-1, model.d)

    observed = []
    for degree in range(0, v+2, 2):
        for subset in combinations(range(v+1), degree):
            # Expand Π Γ_I as a sum of signed word blocks with independent
            # old path projectors. Keep only right last color v.
            by_color = []
            for u in range(v+1):
                block = 0
                for path in paths:
                    c = model.eye
                    for a in subset:
                        c = c @ model.axes[path.index((a, a))]
                    block = block + partial(path, u) @ c @ partial(path, v).conj().T
                tensor = block.reshape(-1, model.d, len(block[0])//model.d,
                                       model.d).transpose(0, 2, 1, 3)
                # On even blades, conjugation by the last axis negates just
                # the coefficients where that axis is occupied.
                occupied = (tensor-z @ tensor @ z)/2
                by_color.append(n*np.linalg.norm(occupied)**2/(len(paths)*model.d))
            observed.append(by_color)
    measured = np.mean(observed, axis=0)
    expected = np.array([sum(np.linalg.norm(partial(path, u))**2 for path in born)
                         for u in range(v+1)])/(2*len(born)*model.d)
    np.testing.assert_allclose(measured, expected, atol=1e-10)
    assert measured.sum() == pytest.approx(0.5)
    assert all(measured[u] >= c2/(2*nu[u])-1e-10 for u in range(v))


def inside(shape, q, strict=False):
    return q >= shape[0] and shape[-1] >= 0 and all(
        x >= y+strict for x, y in zip(shape, shape[1:]))


@pytest.mark.parametrize("p,q", [(128, 128), (137, 138), (256, 512), (160, 10**8)])
def test_many_birth_rows_at_each_size(p, q):
    size = p//8*8
    left, bottom = size//4, size//8
    lo, hi = (9*size*q+39)//40, 23*size*q//100
    for k in (lo, lo+1, (lo+hi)//2, hi-1, hi):
        columns = []
        for t in range(bottom, left+1):
            a, r = divmod(k-t*bottom-comb(t, 2)-comb(left, 2), left)
            old = [a+left-i+(i <= r) for i in range(1, left+1)]
            old += list(reversed(range(bottom, bottom+t)))
            assert sum(old) == k
            assert inside(old+[1], q, strict=True)
            assert inside([old[0]+1]+old[1:]+[1], q, strict=True)
            assert len(old)+1 <= p
            c2 = leading_squared(old+[0], len(old))
            assert c2 >= 1/32
            for row in old[left:]:
                assert c2**2/(2*row) >= 1/(2048*size)
            columns.append(len(old))
        assert len(set(columns)) >= size//8


@pytest.mark.parametrize("p,q", [(128, 128), (143, 144), (256, 512), (128, 10**7)])
def test_shape_code_neighbors_have_common_child(p, q):
    size = p//8*8
    pairs = size//4
    a = min(q//size, 16)
    for k in ((45*size*q+99)//100, 46*size*q//100):
        top, extra = divmod(k-2*a*pairs**2, 2*pairs)

        def shape(index, x):
            values = [top+(i < extra) for i in range(2*pairs)]
            for i in range(pairs):
                mid = a*(2*(pairs-i)-1)
                y = x if i == index else (a if i % 2 else 0)
                values.extend([mid+y, mid-y])
            assert inside(values, q)
            assert sum(values) == k
            return values

        for i in range(pairs):
            for x in range(a):
                first, second = shape(i, x), shape(i, x+1)
                child = list(map(max, first, second))
                assert inside(child, q)
                assert sum(child) == k+1
