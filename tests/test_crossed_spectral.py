"""Check rectangular geometry and the actual LR signs in the Young reference."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from square_recoupling import kernel, subduction, shapes, _cat, dim, action  # noqa: E402


def _rectangles(n):
    return [t for t in shapes(n) if len(set(t)) == 1]


def _degree(t):
    return sum(i*x for i, x in enumerate(t))


def _canonical(s, t, w):
    vector = np.zeros(dim(w))
    indices = _cat((),s,w).reshape(dim(s),-1)[0]
    vector[indices] = subduction(s,t,w)[0][:,0]
    return vector


def test_flip_factor_for_rectangular_sources_or_target():
    count = 0
    for n in range(2,9):
        for h in range(1,n):
            swap = tuple(range(n-h,n)) + tuple(range(n-h))
            for s,t,w in product(shapes(h),shapes(n-h),shapes(n)):
                if len(set(w)) != 1 and max(len(set(s)),len(set(t))) != 1:
                    continue
                if not subduction(s,t,w):
                    continue
                assert len(subduction(s,t,w)) == 1
                flipped = action((),w,swap) @ _canonical(s,t,w)
                sign = (-1)**(_degree(w)-_degree(s)-_degree(t))
                np.testing.assert_allclose(flipped,sign*_canonical(t,s,w),atol=1e-12)
                count += 1
    assert count > 100


def test_classification_and_scalar_phase_observation():
    unbalanced = []
    for n in range(2,10):
        count = 0
        for h,k in product(range(1,n),repeat=2):
            for sides in product(_rectangles(h),_rectangles(k),
                                 _rectangles(n-k),_rectangles(n-h)):
                r,s,a,b = sides
                inputs,outputs,mat = kernel(*sides)
                if not inputs:
                    continue
                assert not any(sum(x[4:]) for x in inputs)
                assert not any(sum(x[1:]) for x in outputs)
                u,v,j,l = map(len,sides)
                if u+l != v+j or r[0]+b[0] != s[0]+a[0]:
                    assert len(inputs) == 1
                    # Empirical phase check only. Unitarity alone would give ±1.
                    assert abs(mat[0,0]-1) < 2e-12
                    count += 1
                else:
                    assert (len({u,v,j,l}) == 1 or len({t[0] for t in sides}) == 1
                            or r == s and a == b or r == a and s == b)
        unbalanced.append(count)
    assert unbalanced == [0,8,26,56,96,136,220,240]
