"""Check all inputs to the point factor and lift, including all copy spaces."""
from itertools import permutations
from math import factorial
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from phase_branches import wedge  # noqa: E402
from point_hook import exterior_frame, peel, point_frame  # noqa: E402
from seed_both import reference  # noqa: E402
from streaming_induction import partitions, tableaux, young_generator  # noqa: E402


@pytest.mark.parametrize("n", range(2,6))
def test_arbitrary_point_split_including_the_entire_residual_permutation(n):
    f = reference(n)
    small = reference(n-1)
    order = {p:i for i,p in enumerate(permutations(range(n-1)))}
    for j in range(n):
        actual = peel(n,j) @ f
        expected = np.zeros_like(actual)
        for a,g in enumerate(permutations(range(n))):
            i = g[j]
            compressed = tuple(v-(v>i) for k,v in enumerate(g) if k != j)
            expected[i*factorial(n-1):(i+1)*factorial(n-1),a] = small[:, order[compressed]]
        np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=0)


def check_intertwiner(shape, degree, frames):
    n = sum(shape)
    dim = next(iter(frames.values())).shape[-1]*len(tableaux(shape))
    u = np.vstack([v.reshape(-1,dim) for v in frames.values()])
    np.testing.assert_allclose(u.T @ u, np.eye(dim), atol=1e-13, rtol=0)
    for j in range(1,n):
        g = list(range(n))
        g[j-1], g[j] = g[j], g[j-1]
        raw = np.kron(young_generator(shape,j),wedge(g,degree))
        for new,v in frames.items():
            block = v.reshape(len(v),v.shape[1],dim)
            target = np.einsum("rs,sad->rad",young_generator(new,j),block)
            np.testing.assert_allclose(block @ raw,target,atol=1e-13,rtol=0)


@pytest.mark.parametrize("n", range(2,8))
def test_point_coupling_every_shape_and_generator(n):
    for shape in map(tuple,partitions(n)):
        check_intertwiner(shape,1,point_frame(shape))


@pytest.mark.parametrize("shape,degree", [
    ((3,1), 0), ((2,2), 2), ((3,1,1), 2), ((3,2,1), 2), ((2,1,1), 3),
])
def test_exterior_lift_consumes_the_antisymmetric_input(shape, degree):
    check_intertwiner(shape,degree,exterior_frame(shape,degree))


@pytest.mark.parametrize("n", range(2,16))
def test_two_hook_multiplicity_and_small_leg_obstruction(n):
    from point_hook import hook_pair_formula, hook_pair_multiplicity
    for j in range(n//2+1):
        for r in range(n):
            for s in range(n):
                copies = hook_pair_formula(n,r,s,j)
                assert copies == hook_pair_multiplicity(n,r,s,j)
                if copies:
                    assert j-1 <= min(r,s,n-1-r,n-1-s)
                    assert abs(r-s) <= 1


@pytest.mark.parametrize("n", range(2,8))
def test_two_hook_formula_against_independent_character_sum(n):
    from point_hook import hook_pair_formula
    # det(I + t g) on the point module counts signed fixed subsets.
    # Division by (1+t) leaves the ordinary hook characters.
    seen = np.zeros((n//2+1,n,n),dtype=np.int64)
    for g in permutations(range(n)):
        visited = set()
        unsigned = np.array([1])
        signed = np.array([1])
        for i in range(n):
            if i in visited:
                continue
            j, length = i, 0
            while j not in visited:
                visited.add(j)
                j = g[j]
                length += 1
            unsigned = np.convolve(unsigned,[1]+[0]*(length-1)+[1])
            signed = np.convolve(signed,[1]+[0]*(length-1)+[(-1)**(length-1)])
        row = np.diff(unsigned[:n//2+1],prepend=0)
        h = np.zeros(n,dtype=np.int64)
        for j in range(n):
            h[j] = signed[j]-(h[j-1] if j else 0)
        seen += row[:,None,None]*np.outer(h,h)
    expected = np.array([[[hook_pair_formula(n,r,s,j) for s in range(n)]
                          for r in range(n)] for j in range(n//2+1)])
    np.testing.assert_array_equal(seen,factorial(n)*expected)


@pytest.mark.parametrize("n", range(2,11))
def test_extreme_channel_squared_norm_from_incidence_projection(n):
    from itertools import combinations
    from math import comb
    k = n//2
    even = set(range(1,n,2))
    subsets = list(map(set,combinations(range(n),k)))
    smaller = list(map(set,combinations(range(n),k-1)))
    inc = np.array([[y <= x for y in smaller] for x in subsets], dtype=float)
    f = np.array([(-1)**len(x & even) for x in subsets])
    residual = f-inc @ np.linalg.lstsq(inc,f,rcond=None)[0]
    div = k+1 if n%2 == 0 else (k+2)/2
    assert np.isclose(residual @ residual/len(subsets),4**k/(div*comb(n,k)),
                      atol=3e-14,rtol=0)


@pytest.mark.parametrize("n", range(2,11))
def test_full_phase_spectrum_including_odd_sizes(n):
    from itertools import combinations
    from math import comb
    from point_hook import alternating_spectrum
    k = n//2
    sets = list(map(set,combinations(range(n),k)))
    mat = np.array([[(-1)**len(x & y) for y in sets] for x in sets],dtype=float)
    spectrum = list(alternating_spectrum(n))
    assert sum(p for _,p in spectrum) == 1
    expected = [value for j,(value,_) in enumerate(spectrum)
                for _ in range(comb(n,j)-(comb(n,j-1) if j else 0))]
    np.testing.assert_allclose(np.linalg.eigvalsh(mat),sorted(expected),atol=5e-12,rtol=0)


@pytest.mark.parametrize("n", range(4,10))
def test_many_hook_inequality_from_signed_subset_orbits(n):
    from itertools import combinations_with_replacement
    from point_hook import reachable_limit
    # Character inner products computed by conjugacy class, independent of
    # the signed-word argument. All leg lengths include both sign twists.
    from math import prod
    from collections import Counter

    def characters():
        for cyc in map(tuple,partitions(n)):
            point = np.array([1],dtype=np.int64)
            subset = point
            for size in cyc:
                point = np.convolve(point,[1]+[0]*(size-1)+[(-1)**(size-1)])
                subset = np.convolve(subset,[1]+[0]*(size-1)+[1])
            hooks = [1]
            for j in range(1,n):
                hooks.append(int(point[j])-hooks[-1])
            rows = np.diff(subset[:n//2+1],prepend=0)
            centralizer = prod(x**c*factorial(c) for x,c in Counter(cyc).items())
            yield hooks,rows,factorial(n)//centralizer

    types = list(characters())
    for t in range(2,5):
        reachable = {}
        for legs in combinations_with_replacement(range(n),t):
            arms = tuple(sorted((min(r,n-1-r) for r in legs),reverse=True))
            counts = sum(size*prod(h[r] for r in legs)*rows for h,rows,size in types)
            assert all(c >= 0 and c % factorial(n) == 0 for c in counts)
            reachable.setdefault(arms,set()).update(j for j,c in enumerate(counts) if c)
            for j,c in enumerate(counts):
                if c:
                    assert 2*j <= sum(arms)+t
                    assert j-1 <= sum(arms[1:])
        for caps in reachable:
            actual = set().union(*(labels for arms,labels in reachable.items()
                                   if all(a <= b for a,b in zip(arms,caps,strict=True))))
            assert actual == set(range(reachable_limit(n,caps)+1))
