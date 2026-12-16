from itertools import permutations, product
from math import factorial, sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from fourier_extension import extension, matching_input, query_boundary, subgroup_rows  # noqa: E402
from seed_both import reference  # noqa: E402


@pytest.mark.parametrize("n",range(1,7))
def test_complete_fourier_columns_and_reflections(n):
    f = reference(n)
    for m in range(n):
        positions = subgroup_rows(m,n)
        w = extension(m,n)
        small = reference(m) if m else np.ones((1,1))
        np.testing.assert_allclose(w @ small,f[:,positions],atol=5e-14,rtol=0)
        np.testing.assert_allclose(w.T @ w,np.eye(factorial(m)),atol=5e-14,rtol=0)
        phases = np.ones(factorial(n))
        phases[positions] = -1
        np.testing.assert_allclose(f-2*w @ (w.T @ f),f*phases,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n",range(2,7))
def test_tower_composition_and_nested_subgroups(n):
    for k in range(1,n):
        for m in range(k):
            w = extension(k,n)
            x = extension(m,n)
            np.testing.assert_allclose(w @ extension(m,k),x,atol=2e-14,rtol=0)
            np.testing.assert_allclose(w @ (w.T @ x),x,atol=2e-14,rtol=0)


@pytest.mark.parametrize("b",range(1,7))
def test_alternating_phase_and_subcube_query_bound(b):
    inputs = list(product(range(2),repeat=b))
    for s in inputs:
        g = matching_input(s)
        assert sum(g[i]%2 for i in range(1,2*b,2))==b-sum(s)
    for k in range(b+1):
        selected = range(0,2*k,2)
        for s in inputs[:3]:
            g = matching_input(s)
            boundary = query_boundary(inputs,selected,g[:2*k:2])
            assert np.isclose(np.linalg.norm(boundary,ord=2),sqrt(k))
    if b<=3:
        for targets in permutations(range(2*b),2):
            boundary = query_boundary(inputs,[0,1],targets)
            assert np.linalg.norm(boundary,ord=2)<=1+1e-12
