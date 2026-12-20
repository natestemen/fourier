"""Physical signed-word merges and short codes for the harmonic envelope."""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import isqrt, sqrt

import numpy as np
import pytest

from experiments.blade_group import generators, shuffles
from experiments.hook_recursion import forward, inverse, seed
from experiments.panel_swap import _chain_basis
from experiments.pieri_stream import padded, transpose
from experiments.square_recoupling import action, shapes, subduction, words
from experiments.streaming_induction import tableaux, young_generator


def _roundtrip(parts, s):
    """Both restricted axes, with monotone high bits packed by differences."""
    length = 1 << ((isqrt(4*s)-1).bit_length())
    total = 0
    decoded = []
    for data in (parts, transpose(parts)):
        data = padded(data, max(len(data), length))
        result = []
        t = 1
        while t <= length:
            values = data[t-1:min(length, 2*t-1)]
            divisor = (4*s+t*t-1)//(t*t)
            width = (divisor-1).bit_length()
            hi, lo = zip(*(divmod(x, divisor) for x in values))
            assert hi[0] <= t and max(lo) < 1 << width
            bits = []
            previous = t
            for q in hi:
                bits += [0]*(previous-q)+[1]
                previous = q
            bits += [0]*previous
            assert len(bits) == t+len(values)
            total += len(bits)+width*len(values)
            decreasing = [t+j-i for j,i in enumerate(k for k,b in enumerate(bits) if b)]
            result.extend(q*divisor+r for q,r in zip(decreasing, lo, strict=True))
            t *= 2
        decoded.append(result)
    top, heights = decoded
    tail = transpose(tuple(max(0, x-length) for x in heights))
    assert tuple(x for x in top if x)+tail == parts
    return total


@pytest.mark.parametrize("s", [1, 2, 3, 5, 16, 31, 64, 199, 313, 512])
def test_shape_code_for_intermediate_cuts(s):
    rng = np.random.default_rng(210+s)
    for _ in range(4):
        full = tuple(4*s//i for i in range(1,4*s+1))
        roof = full[0]
        shape = []
        for x in full:
            roof = min(roof, x)
            if rng.random() < .03:
                roof = int(rng.integers(0, roof+1))
            if roof:
                shape.append(roof)
        for part in (full, tuple(shape)):
            bits = _roundtrip(part, s)
            assert bits < 120*sqrt(s)
            assert (6*isqrt(s)+4)*bits < 1200*s


@lru_cache(None)
def _double_words(lam, k):
    """Dense column check of two inverse and one forward word call."""
    runs, copy, _, _ = seed(lam, k, k)
    size = sum(lam)
    signs = tuple(sign for _, sign in runs)*2
    cells = list(product(shuffles(size, size), tableaux(lam), tableaux(lam)))
    out = defaultdict(lambda: np.zeros(len(cells)))
    for c, (subset, p, q) in enumerate(cells):
        for left, x in inverse(runs, copy, p).items():
            for right, y in inverse(runs, copy, q).items():
                a, b = iter(left), iter(right)
                row = tuple(next(b)+len(runs) if j in subset else next(a)
                            for j in range(2*size))
                for (chain, path), amp in forward(row, signs).items():
                    out[chain, path][c] += x*y*amp
    stacks = {}
    for shape in shapes(2*size):
        chains, expansion = _chain_basis(lam, shape, runs)
        data = np.array([[out[copy+tail, p] for tail in chains] for p in tableaux(shape)])
        if not data.size or np.linalg.norm(data) < 1e-12:
            continue
        stacks[shape] = (data, expansion)
    gram = sum(a.reshape(-1,len(cells)).T @ a.reshape(-1,len(cells))
               for a, _ in stacks.values())
    np.testing.assert_allclose(gram, np.eye(len(cells)), atol=2e-13)
    return stacks


@pytest.mark.parametrize("lam,k", [((2, 1),1), ((1, 1, 1),1)])
def test_physical_lr_code_and_independent_induction_formula(lam, k):
    steps = generators(lam, lam)
    twin = _double_words(lam, k)
    _, _, z, sign = seed(lam, k, k)
    n = sum(lam)
    states = list(product(shuffles(n, n), tableaux(lam), tableaux(lam)))
    for shape, (actual, lift) in twin.items():
        for j, op in enumerate(steps, 1):
            target = np.einsum("ij,jbc->ibc", young_generator(shape,j), actual)
            np.testing.assert_allclose(actual @ op, target, atol=3e-13)
        irreps = subduction(lam, lam, shape)
        assert np.linalg.matrix_rank(actual[0], tol=1e-10) == len(irreps)
        if shape == (3, 2, 1):
            assert len(irreps) == 2
        scale = sqrt(len(tableaux(shape))/len(states))
        order = words((),shape)
        for c, (subset, p, q) in enumerate(states):
            perm = tuple(i for i in range(2*n) if i not in subset)+subset
            op = action((), shape, perm)
            expected = np.zeros(actual.shape[:2])
            for embedding in irreps:
                vec = np.zeros(len(order))
                for j, suffix in enumerate(words(lam, shape)):
                    vec[order.index(p+suffix)] = embedding[j, words((),lam).index(q)]
                active = (op @ vec)[[order.index(t) for t in tableaux(shape)]]
                label = sign * (lift.T @ embedding[:, words((),lam).index(z)])
                expected += scale * np.outer(active, label)
            np.testing.assert_allclose(actual[:,:,c], expected, atol=3e-13)


def _tail(inner, outer, k):
    lengths = padded(inner, len(outer))
    horizontal = tuple((u-v, 1) for u,v in zip(outer[:k], lengths[:k], strict=True))
    after = outer[:k]+lengths[k:]
    bottom = tuple((sum(x >= i for x in outer[k:])-sum(x >= i for x in after[k:]), -1)
                   for i in range(1,k+1))
    pieces = tuple(i+1 for i, (n, _) in enumerate(horizontal) for _ in range(n))
    pieces += tuple(i+1 for j in range(1,k+1) for i in range(k,len(outer))
                    if after[i]<j<=outer[i])
    assert len(pieces)==sum(outer)-sum(inner)
    return pieces, horizontal+bottom


@pytest.mark.parametrize("lam,a,b", [
    ((2, 1), (1,), (1,)), ((2, 1), (2,), (1, 1)), ((2, 1), (1, 1), (1,)),
    ((1, 1, 1), (1,), (1,)), ((1, 1, 1), (1,), (1, 1)),
])
def test_both_padded_tails_lie_in_signed_registers(lam,a,b):
    n = sum(lam)
    size = sum(a)+sum(b)
    x, x_runs = _tail(a, lam, 1)
    y, y_runs = _tail(b, lam, 1)
    cells = list(product(shuffles(n,n), tableaux(lam), tableaux(lam)))
    forced = tuple(range(size+len(x), 2*n))
    ids = [cells.index((subset+forced,p+x,q+y)) for subset, p, q in
           product(shuffles(sum(a),sum(b)),tableaux(a),tableaux(b))]
    mass = np.zeros((len(ids),)*2)
    for outer, (data, _) in _double_words(lam, 1).items():
        for inner in shapes(size):
            _, tails = _chain_basis(inner, outer, x_runs+y_runs)
            if not tails.size:
                continue
            for p in tableaux(inner):
                rows = [tableaux(outer).index(p+q) for q in words(inner,outer)]
                small = np.einsum("ts,tci->sci", tails, data[rows][:,:,ids])
                small = small.reshape(-1,len(ids))
                mass += small.T @ small
    np.testing.assert_allclose(mass, np.eye(len(ids)), atol=3e-13)
