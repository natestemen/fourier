"""Check both indices, stabilizer blocks and normalization of wreath routing."""

from itertools import groupby, permutations, product
from math import factorial, prod, sqrt

import numpy as np

from experiments.wreath_routing import (
    act, buckets, inverse, multiply, route, stable, two_site_fourier, unroute,
)


def test_all_three_site_routes():
    seen = set()
    for labels in product(range(3), repeat=3):
        indices = tuple(product(*(range((1, 1, 2)[t]) for t in labels)))
        for p, i0, j0 in product(permutations(range(3)), indices, indices):
            result = route(labels, p, i0, j0)
            sigma, left, right, h, i, j = result
            assert sigma == tuple(sorted(labels, reverse=True))
            assert act(h, sigma) == sigma
            assert stable(act(left, sigma)) == left
            assert stable(act(right, sigma)) == right
            assert act(right, sigma) == act(inverse(p), labels)
            assert all(max(x, y) < (1, 1, 2)[t] for t, x, y in zip(sigma, i, j, strict=True))
            assert unroute(*result) == (labels, p, i0, j0)
            seen.add(result)
    assert len(seen) == 6**3 * factorial(3)


def test_two_site_fourier_and_product_law():
    group, keys, fourier = two_site_fourier()
    assert fourier.shape == (72, 72)
    np.testing.assert_allclose(fourier @ fourier.T, np.eye(72), atol=2e-14, rtol=0)
    index = {element: k for k, element in enumerate(group)}
    unit = (0, 1, 2)
    generators = [(((1, 0, 2), unit), (0, 1)), (((1, 2, 0), unit), (0, 1)),
                  ((unit, unit), (1, 0))]
    offset = 0
    for (sigma, _), entries in groupby(keys, key=lambda key: key[0]):
        d = (1 if sigma[0] == sigma[1] else 2) * prod((1, 1, 2)[t] for t in sigma)
        assert len(list(entries)) == d*d
        matrices = fourier[offset:offset+d*d].T.reshape(72, d, d) * sqrt(72/d)
        offset += d*d
        for g in generators:
            products = [index[multiply(g, x)] for x in group]
            np.testing.assert_allclose(matrices[index[g]] @ matrices, matrices[products],
                                       atol=2e-14, rtol=0)
    assert offset == 72


def test_dyadic_factor_layout():
    for sizes in [(), (0,), (1,)*19, (3, 1, 1, 5, 7, 2, 0, 3), (0, 33, 8, 9, 128)]:
        n = sum(sizes)
        layout = buckets(sizes)
        seen = []
        for p, ids in layout.items():
            assert len(ids) == n//(p//2+1)
            live = [i for i in ids if i is not None]
            assert live == [i for i, m in enumerate(sizes) if p//2 < m <= p]
            seen.extend(live)
        assert sorted(seen) == [i for i, m in enumerate(sizes) if m]
        assert sum(p**1.5 * len(ids) for p, ids in layout.items()) <= 10*n**1.5
