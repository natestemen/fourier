"""The high reverse-spin frame against independent forward Young matrices."""
import numpy as np
import pytest

from experiments import merge_spin_frame as sf


@pytest.mark.parametrize("k,h,l,m", [
    (4, 1, 1, 1), (6, 2, 1, 2), (7, 2, 2, 2),
    (7, 3, 0, 3), (8, 3, 1, 3), (8, 3, 1, 2),
    (8, 4, 0, 4),
])
def test_spin_frame_against_ordinary_young_action(k, h, l, m):
    f = sf.reverse_frame(h, l, m)
    p, seed, base, paths = sf.young_reference(k, h, l, m)
    q, _ = sf.spin_projector(k, h, l, m)
    tol = 3.e-13
    ident = np.eye(2**m)
    np.testing.assert_allclose(f.T @ f, ident, atol=tol)
    np.testing.assert_allclose(base.T @ base, ident, atol=tol)
    np.testing.assert_allclose(f @ p @ f.T, q, atol=tol)
    np.testing.assert_allclose(q @ q, q, atol=tol)
    np.testing.assert_allclose(q @ f @ seed, 0., atol=tol)
    np.testing.assert_allclose(f @ seed, sf.seed_from_spin(k, h, l, m), atol=tol)
    assert seed[0] > 0 and (f @ seed)[0] > 0
    for i in range(m-1):
        actual = f @ (base.T @ sf.exchange(paths, k+i) @ base) @ f.T
        swap = sf.swap(m, i, i+1)
        np.testing.assert_allclose(actual, swap, atol=tol)
        np.testing.assert_allclose(swap @ (f @ seed), f @ seed, atol=tol)
    for i in range(m):
        contents = np.array([c[k+i] for _, c in paths])
        actual = f @ (base.T @ (contents[:, None]*base)) @ f.T
        rev = sf.symmetric_sum(h, l, m, i)+sum(sf.swap(m, i, j) for j in range(i+1, m))
        np.testing.assert_allclose(actual, (k+h-2)*ident-rev, atol=tol)


@pytest.mark.parametrize("h,l,m", [(4, 3, 1), (5, 1, 3), (6, 4, 5)])
def test_up_projector_limit_and_first_derivative(h, l, m):
    k = 1.e7
    p, skew = sf.spin_projector(k, h, l, m)
    up = np.diag([float(bits[0]) for bits in sf.words(m)])
    np.testing.assert_allclose(k*(p-up), (skew @ up-up @ skew)/2, atol=1.e-5)
    energy = p.copy()
    for i in range(1, m):
        perm = sf.swap(m, 0, i)
        energy += perm @ p @ perm
    eig, vectors = np.linalg.eigh(energy)
    assert abs(eig[0]) < 2.e-13 and eig[1] > .99
    assert abs(vectors[0, 0]) > .9999999


def test_empty_spin_frame_and_invalid_width():
    np.testing.assert_allclose(sf.reverse_frame(0, 0, 0), [[1.]])
    with pytest.raises(ValueError, match="symmetric letters"):
        sf.reverse_frame(1, 1, 2)


@pytest.mark.parametrize("h,m,rho", [
    (1, 1, (1,)), (3, 2, (2, 1)), (4, 3, (1, 1)),
])
def test_cocycle_reference_stars_are_physical_spin_swaps(h, m, rho):
    from experiments.merge_cocycle import Separated

    space = Separated(h, m, rho)
    f = sf.reverse_frame(h, sum(rho), m)
    frame = np.kron(np.eye(len(space.eye)//len(f)), f)
    for i, star in enumerate(space.spin_stars):
        physical = space.zeros.copy()
        for start in range(0, len(physical), len(f)):
            path, _ = space.paths[start]
            if path[i] <= 2:
                local = sum(v <= 2 for v in path[:i])
                block = slice(start, start+len(f))
                physical[block, block] = sf.symmetric_sum(h, sum(rho), m, local)
        np.testing.assert_allclose(frame @ star @ frame.T, physical, atol=3.e-13)
