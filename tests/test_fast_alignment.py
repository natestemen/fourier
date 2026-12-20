"""Check the local frame completion, amplification and full Clifford exchange."""
from math import ceil, log, pi, sin, sqrt

import numpy as np
import pytest
from scipy.linalg import det

from experiments.fast_alignment import local_steps, prefix_schedule, transfer
from experiments.mixed_spin import pair_scalars
from experiments.rectangle_spin import volume
from experiments.spin_phase import blade, gamma
from experiments.square_spin import frequencies


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3.e-11, rtol=0)


@pytest.mark.parametrize("p, gap", [(2, 4), (4, 1), (6, 2), (8, 3), (16, 5),
                                     (26, 7), (32, 13), (48, 15), (64, 16)])
def test_each_step_is_local_and_proper(p, gap):
    b, partial, rounds = prefix_schedule(p, gap)
    prev = np.vstack((np.zeros((p, p)), np.eye(p)))
    for j, (q, rotation, frame) in enumerate(local_steps(b, partial, rounds)):
        active = np.block([[q, np.zeros_like(q)], [np.zeros((p, p)), np.eye(p)]])
        close(rotation.T @ rotation, np.eye(len(rotation)))
        close(det(rotation), 1.)
        close(active @ active.T, np.eye(len(rotation)))
        close(frame.T @ frame, np.eye(p))
        close(b[j::gap] @ q.T @ q, b[j::gap])
        close(prev + active.T @ ((rotation-np.eye(len(rotation))) @ (active @ prev)), frame)
        prev = frame
    close(prev[:p], sin(pi/(4*rounds+2))*np.eye(p))
    aligned = transfer(p, gap)
    close(aligned.T @ aligned, np.eye(2*p))
    close(aligned[:, p:], np.vstack((np.eye(p), np.zeros((p, p)))))


@pytest.mark.parametrize("p", [8, 24, 50, 96, 128])
def test_partial_sums_and_low_mode_projections(p):
    gap = ceil(4*p**(1/3))
    b, partial, rounds = prefix_schedule(p, gap)
    close(partial[-1], np.eye(p))
    assert max(np.linalg.norm(x, 2) for x in partial) <= sqrt(ceil(p/gap))*log(2*p)
    assert rounds <= 2*sqrt(ceil(p/gap))*log(2*p)
    modes = frequencies(p)[2]
    for j in range(min(gap, p)):
        rows = np.vstack((b[j::gap], modes[:, 0]))
        axes, _ = np.linalg.qr(rows.T)
        overlaps = axes.T @ modes[:, 1:3]
        assert np.linalg.norm(overlaps, 2) < 16*sqrt(ceil(p/gap))/p


def test_spin_lift_exchanges_the_copy_and_cleans_scratch():
    p = 4
    rng = np.random.default_rng(82)
    gauge, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))
    xi = [gauge @ a @ gauge.conj().T for a in gamma(p)]
    parity = volume(xi)
    public = gamma(2*p)
    axes = [np.kron(1j*a @ parity, np.eye(16)) for a in xi]
    axes.extend(np.kron(parity, a) for a in public[p:])

    # Lift the computed rotation by factoring it into an even number of
    # Householder reflections. Conjugation by one axis gives minus a reflection.
    matrix = transfer(p, 2)
    lift = np.eye(64)
    for j, basis in enumerate(np.eye(2*p)):
        v = matrix[:, j]-basis
        if np.linalg.norm(v) < 1.e-12:
            continue
        v /= np.linalg.norm(v)
        matrix -= 2*np.outer(v, v @ matrix)
        lift = lift @ np.einsum("i,iab->ab", v, axes)
    close(matrix, np.eye(2*p))
    for i in range(p):
        close(lift @ axes[p+i] @ lift.conj().T, axes[i])

    pairs = [-1j*public[p+i] @ public[i] for i in range(p)]
    direct = np.zeros((64, 64), complex)
    exposed = np.zeros((16, 16), complex)
    for mask in range(1 << p):
        n = mask.bit_count()
        exposed += (-1)**(n*(n-1)//2)*blade(pairs, mask)/4
        direct += np.kron(blade(xi, mask), blade(public, mask).conj().T)/4
    close(lift @ np.kron(np.eye(4), exposed) @ lift.conj().T, direct)


@pytest.mark.parametrize("p", [4, 8, 16, 48])
def test_low_modes_on_uncompressed_pair_blocks(p):
    rows, _, modes = frequencies(p)
    low = rows @ modes[:, 1:3]
    left, right = gamma(2)
    minus, plus = (right-left)/sqrt(2), (right+left)/sqrt(2)
    for x, y in [(0, 1), (0, p-1), (p//2, p//2+1), (p-2, p-1)]:
        a, b, c = pair_scalars(2*x, 2*y)
        t = np.block([[a*minus+b*plus, c*minus], [c*minus, -a*minus+b*plus]])
        close(t @ t, np.eye(4))
        for f in low.T:
            last = np.diag(np.repeat([f[y], f[x]], 2))
            other = t @ last @ t
            cross = np.linalg.norm(other[:2, 2:], 2)
            close(cross, abs(f[x]-f[y])*c*sqrt(a*a+b*b))
            assert cross*p**2 < 80
            assert np.linalg.norm(last @ other-other @ last, 2)*p**3 < 1000


@pytest.mark.parametrize("degree", [3, 5])
def test_count_and_recover_the_intersecting_blades(degree):
    ops = gamma(8)
    rng = np.random.default_rng(5)
    x = np.zeros_like(ops[0])
    target = np.zeros_like(x)
    selected = [0, 3, 4]
    for mask in range(1 << len(ops)):
        if mask.bit_count() == degree:
            term = rng.normal()*blade(ops, mask)
            x += term
            if any(mask & (1 << i) for i in selected):
                target += term
    y = sum((x+ops[i] @ x @ ops[i])/2 for i in selected)
    nodes = np.arange(1, degree+1)/degree
    # Exact interpolation of the degree-(h-1) polynomial after division by z.
    weights = np.linalg.solve(np.vander(nodes, increasing=True).T, 1/np.arange(1, degree+1))
    recovered = np.zeros_like(x)
    for z, weight in zip(nodes, weights, strict=True):
        averaged = y
        for i in selected:
            averaged = ((1+z)*averaged-(1-z)*ops[i] @ averaged @ ops[i])/2
        recovered += (weight/z)*averaged
    close(recovered, target)
    for i in selected:
        close(ops[i] @ (x-target)+(x-target) @ ops[i], 0)
