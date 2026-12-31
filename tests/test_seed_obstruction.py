"""Inverse cell witnesses for the restricted preparation on fixed margins."""

from itertools import product
from math import exp, prod

import numpy as np
import pytest

from experiments.exterior_window import exterior
from experiments.pieri_stream import difference, strip


def _seed(h, s, i, j, chosen):
    q = 6*h
    mu = tuple(range(q-1, 0, -1))
    lam = tuple(q+1-t + (s-3)*(t <= 2*h) for t in range(1, q+1))
    target = chosen | set(range(j-h+1, j+1))
    rest = sorted(set(range(1, q+1)) - target)
    steps = [set(rest[:2*h]), set(rest[2*h:])] + [set(range(1, 2*h+1))]*(s-2)
    steps[i-1] = target
    path = [mu]
    for step in steps:
        assert len(step) == 2*h
        dest = tuple(x + (t in step) for t, x in enumerate(path[-1]+(0,)*(q-len(path[-1])), 1))
        dest = tuple(x for x in dest if x)
        assert strip(path[-1], dest, -1)
        assert all(x >= y for x, y in zip(dest, dest[1:]))
        path.append(dest)
    assert path[-1] == lam
    return path


def _inverse_column(r, s, t):
    """Output T and fixed R,S specify one row of the forward exterior matrix."""
    wedge = exterior(r, s, sum(t)-sum(s))
    output = tuple(sorted(difference(s, t)))
    amplitudes = wedge.matrix[wedge.outputs.index(output)]
    np.testing.assert_allclose(amplitudes @ amplitudes, 1, atol=2e-13, rtol=0)
    return {nodes: a*a for nodes, a in zip(wedge.inputs, amplitudes, strict=True)}


@pytest.mark.parametrize("h,s,i,j", [(2, 5, 3, 8), (2, 4, 4, 10), (4, 6, 4, 16), (4, 5, 5, 20)])
def test_promised_inverse_prefix_and_shared_v_values(h, s, i, j):
    # Use the full cube at h=2 and its middle half at h=4.
    variable = range(h//4, h-h//4)
    laws = {}
    for bits in product((0, 1), repeat=len(variable)):
        choice = dict(zip(variable, bits, strict=True))
        f = {2*t+1+choice.get(t, 0) for t in range(h)}
        path = _seed(h, s, i, j, f)
        # Check the full predecessor cone in the small cases. The dense
        # minor reference enumerates subsets even when every wire is forced.
        if h == 2:
            for row in range(s, i-1, -1):
                for col in range(6*h, j-1, -1):
                    if (row, col) == (i, j):
                        continue
                    t = path[row][:col]
                    r, top = t[:-1], path[row-1][:col]
                    law = _inverse_column(r, top, t)
                    expected = tuple(sorted(difference(path[row-1][:col-1], r)))
                    assert law.keys() == {expected}

        t = path[i][:j]
        r, top = t[:-1], path[i-1][:j]
        law = _inverse_column(r, top, t)
        y = {l: length-l for l, length in enumerate(r, 1)}
        xj = t[-1]-j
        forced = f | set(range(j-h+1, j))
        free = set(y) - forced
        assert len(law) == len(free)+1
        alpha2 = prod((y[l]-xj)/(y[l]+1-xj) for l in free)
        assert alpha2 >= exp(-2)
        laws[bits] = {}
        for l in free:
            subset = frozenset(forced | {l})
            nodes = tuple(sorted(y[u] for u in subset))
            expected = alpha2/(y[l]-xj) * prod(1-1/(y[l]-y[u]) for u in free if u != l)
            np.testing.assert_allclose(law[nodes], expected, rtol=3e-12, atol=0)
            laws[bits][subset] = law[nodes]
    for bits, probabilities in laws.items():
        for k in range(len(bits)):
            other = bits[:k] + (1-bits[k],) + bits[k+1:]
            common = probabilities.keys() & laws[other].keys()
            assert len(common) == 1
            assert probabilities[next(iter(common))] >= exp(-12)/(16*h)
