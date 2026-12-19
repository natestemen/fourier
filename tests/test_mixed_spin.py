"""Homogeneous spin converters with redundant axes and their pair layers."""
from itertools import combinations
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from mixed_spin import (  # noqa: E402
    double_staircase, full_bridge, gamma, intertwiner, jm_ops, mixed_source,
    ordinary_copies, ordinary_dimension, pad_shifted, pad_spin, pair_rotor,
    pair_scalars, shifted_content, shifted_dimension, shifted_ops, shifted_words,
    signed_swap, spin_generators, staircase, staircase_source, tableaux, young_generator,
)


def close(a,b,tol=5e-12):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


@pytest.mark.parametrize("p", range(1,16))
def test_two_homogeneous_sizes(p):
    for q in range(p,18):
        assert shifted_dimension(double_staircase(p,q)) == ordinary_dimension((q,)*p)
    delta = staircase(p)
    assert ordinary_dimension(delta) == 2**(sum(delta)-p)*shifted_dimension(delta)


@pytest.mark.parametrize("shape", [(2,), (3,1), (4,), (6,), (5,1), (4,2), (3,2,1)])
def test_shifted_generators_jm_and_coxeter(shape):
    ops = shifted_ops(shape)
    jm = list(jm_ops(shape))
    eye = np.eye(len(ops[0]))
    assert len(shifted_words(shape)) == shifted_dimension(shape)
    for i,t in enumerate(ops):
        close(t,t.T.conj())
        close(t @ t,eye)
        close(t-t @ jm[i] @ t,jm[i+1])
        for j,s in enumerate(ops[:i]):
            if j == i-1:
                close(t @ s @ t,s @ t @ s)
            else:
                close(t @ s,-s @ t)


@pytest.mark.parametrize("shape", [(2,), (3,1), (4,2), (5,1), (3,2,1)])
def test_even_rotors_simultaneously_reduce_each_matching(shape):
    axes = gamma(sum(shape))
    ops = shifted_ops(shape)
    for offset in [0,1]:
        rot = np.eye(len(ops[0]))
        for i in range(offset,len(ops),2):
            rot = pair_rotor(shape,i) @ rot
        close(rot.T.conj() @ rot,np.eye(len(rot)))
        for i in range(offset,len(ops),2):
            v = np.kron(np.eye(len(shifted_words(shape))),(axes[i+1]-axes[i])/sqrt(2))
            close(rot @ v @ rot.T.conj(),ops[i])


@pytest.mark.parametrize("small,big", [
    ((2,), (3,1)), ((3,1), (3,2,1)), ((4,), (5,1)), ((2,), (4,2)),
])
def test_bare_spin_and_shifted_prefix_inclusions(small,big):
    for p,source,target in [
        (pad_spin(sum(small),sum(big)),spin_generators(sum(small)),spin_generators(sum(big))),
        (pad_shifted(small,big),shifted_ops(small),shifted_ops(big)),
    ]:
        close(p.T @ p,np.eye(p.shape[1]))
        for i,t in enumerate(source):
            close(p @ t,target[i] @ p)


@pytest.mark.parametrize("p,q", [(1,2),(1,4),(2,2),(2,3),(2,4),(3,2)])
def test_rectangle_bridge_every_generator(p,q):
    left,right = mixed_source((q,)*p),shifted_ops(double_staircase(p,q))
    f = intertwiner(left,right)
    close(f.T.conj() @ f,np.eye(len(f)))
    for a,b in zip(left,right,strict=True):
        close(f @ a,b @ f)


def test_staircase_bridge_every_generator():
    left,right = staircase_source(3),ordinary_copies(staircase(3),8)
    f = intertwiner(left,right)
    close(f.T.conj() @ f,np.eye(len(f)))
    for a,b in zip(left,right,strict=True):
        close(f @ a,b @ f)


@pytest.mark.parametrize("p,q", [(1,2),(2,2)])
def test_exterior_coupling_from_just_the_two_homogeneous_bridges(p,q):
    extractor = full_bridge(p,q,3)
    close(extractor.T.conj() @ extractor,np.eye(extractor.shape[1]))
    for i in range(p*q-1):
        src = np.kron(young_generator((q,)*p,i+1),signed_swap(p*q,i))
        target = np.kron(young_generator(staircase(3),i+1),np.eye(8))
        close(extractor @ src,target @ extractor)


@pytest.mark.parametrize("p", [2,3])
def test_forced_mismatch_and_exact_orbit_size(p):
    beta = double_staircase(p,p)
    for w in shifted_words(beta):
        bad = 0
        for j in range(0,p*p-1,2):
            x,y = (shifted_content(w,i) for i in (j,j+1))
            a,b,c = pair_scalars(x,y)
            if c:
                assert a*a+b*b <= 1/3+1e-14
                bad += 1
        assert bad >= p//2


@pytest.mark.parametrize("p,q", [(2,2),(2,4)])
def test_mixed_fiber_output_probability_bound(p,q):
    src,target = mixed_source((q,)*p),shifted_ops(double_staircase(p,q))
    f = intertwiner(src,target)
    n = p*q
    d = 2**(n//2)
    t = tableaux((q,)*p).index(tuple(i for i in range(1,p+1) for _ in range(q)))
    stack = f[:,t*d:(t+1)*d].reshape(-1,d,d)
    for w,block in zip(shifted_words(double_staircase(p,q)),stack,strict=True):
        bad = sum(abs(shifted_content(w,i)-shifted_content(w,i+1))>1 for i in range(0,n,2))
        assert np.linalg.norm(block)**2/d <= ((1+1/sqrt(3))/2)**bad+1e-12


@pytest.mark.parametrize("shifted", [False,True])
def test_dispersed_windows_cross_every_antidiagonal(shifted):
    from mixed_spin import dispersed_staircase
    b = 2
    k = 4*b*16*b*b+11
    start,cells = dispersed_staircase(k,b,shifted)
    assert start < len(cells)
    seen = set()
    for i,j in cells:
        assert not i or (i-1,j) in seen
        assert j == (i if shifted else 0) or (i,j-1) in seen
        seen.add((i,j))
    for i in range(start,len(cells)-b+1):
        for (r,c),(u,v) in combinations(cells[i:i+b],2):
            assert (r-u)*(c-v) < 0
            assert abs(c-r-v+u) >= 16*b*b


@pytest.mark.parametrize("shifted", [False,True])
@pytest.mark.parametrize("xs", [(0,128), (1,320,910,1234)])
def test_exact_packet_polar_including_projective_cocycle(shifted,xs):
    from mixed_spin import packet, relative_polar
    full,bare = packet(xs,shifted)
    z,s,u = relative_polar(full,bare)
    assert np.linalg.norm(z-np.eye(len(z)),ord=2) < 1/8
    assert min(s) > 7/8
    for t,v in zip(full,bare,strict=True):
        close(t @ u,u @ v)
    close(u @ u.T.conj(),np.eye(len(z)))


@pytest.mark.parametrize("n", range(2, 26, 2))
def test_fixed_envelopes_cover_every_ordinary_and_shifted_prefix(n):
    from mixed_spin import spin_envelopes

    def shapes(total, cap):
        if total == 0:
            yield ()
        for a in range(1, min(total, cap)+1):
            for suffix in shapes(total-a, a):
                yield (a,)+suffix

    ordinary, shifted = spin_envelopes(n)
    assert not sum(ordinary) % 2 and not sum(shifted) % 2
    assert sum(shifted) <= sum(ordinary)
    assert all(x > y for x, y in zip(shifted, shifted[1:]))
    max_ordinary = [0]*len(ordinary)
    max_shifted = [0]*len(shifted)
    for shape in shapes(n, n):
        assert all(w <= ordinary[i] for i, w in enumerate(shape))
        for i, w in enumerate(shape):
            max_ordinary[i] = max(max_ordinary[i], w)
        if len(set(shape)) == len(shape):
            assert all(w <= shifted[i] for i, w in enumerate(shape))
            for i, w in enumerate(shape):
                max_shifted[i] = max(max_shifted[i], w)
            # Build the suffix in row order. Every intermediate shape
            # must stay strict, including creation of a new diagonal.
            path = list(shape)
            for i, length in enumerate(shifted):
                if i == len(path):
                    path.append(0)
                while path[i] < length:
                    path[i] += 1
                    assert all(x > y for x, y in zip(path, path[1:]))
            assert tuple(path) == shifted
    for envelope, maxima in [(ordinary, max_ordinary), (shifted, max_shifted)]:
        assert all(maxima)
        maxima[0] += sum(maxima) % 2
        assert envelope == tuple(maxima)
