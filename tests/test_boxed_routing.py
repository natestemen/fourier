"""Square padding, terminal control at open cuts and bounded-side charges."""
from math import ceil, log2, sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fused_frontier import _initial, _step, schedules  # noqa: E402
from panel_swap import direct_panel  # noqa: E402
from pieri_stream import contains  # noqa: E402
from skew_uniform import binary_chain  # noqa: E402
from strip_exchange import _paths  # noqa: E402


@pytest.mark.parametrize("lo,hi,v", [
    ((), (2, 1), 4), ((1,), (3, 1), 4), ((2, 1), (3, 2), 3),
    ((1,), (2, 1), 6), ((), (1, 1), 4), ((1,), (2, 2), 3),
])
def test_square_dummy_cells_preserve_full_skew_matrix(lo, hi, v):
    e = sum(hi)-sum(lo)
    h, w = ceil(sqrt(v)), hi[0]
    delta = tuple(min(h, max(0, v-e-i*h)) for i in range(h))
    base = (w,)*h+lo
    end = tuple(w+t for t in delta)+hi
    suffix = tuple(i for i, t in enumerate(delta, 1) for _ in range(t))
    padded = _paths(base, end)
    index = {word: i for i, (word, _) in enumerate(padded)}
    embedding = np.zeros((len(padded), len(_paths(lo, hi))))
    for c, (word, contents) in enumerate(_paths(lo, hi)):
        j = index[tuple(x+h for x in word)+suffix]
        embedding[j, c] = 1
        assert padded[j][1][:e] == tuple(x-h for x in contents)
    for a in range(1, e):
        op = direct_panel(base, end, a, e-a)
        np.testing.assert_allclose(op @ embedding,
                                   embedding @ direct_panel(lo, hi, a, e-a),
                                   rtol=0, atol=3e-14)


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("v,h,r,s", [
    ((2, 1), (1, 2), (3, 1), (3, 1)),
    ((1, 1), (1, 1), (2, 1), (2, 1)),
    ((1, 2), (1, 1, 2), (1,), (2,)),
])
def test_reverse_support_for_each_terminal_peak(order, v, h, r, s):
    basis = tuple(sorted(_initial(v, h, r, s, True)))
    layers = []
    p, q = len(v), len(h)
    for i, j in schedules(p, q)[order]:
        new_basis, mat = _step(basis, p-i+j, 1 << (i*q+j), True, v[i])
        layers.append((basis, mat))
        basis = new_basis
    peaks = [path[q] for path, _ in basis]
    assert len(set(peaks)) > 1
    states = np.eye(len(peaks))
    for labels, mat in reversed(layers):
        states = mat.T @ states
        for r_idx, c_idx in zip(*np.nonzero(abs(states) > 1e-14)):
            assert all(contains(peaks[c_idx], vertex) for vertex in labels[r_idx][0])


@pytest.mark.parametrize("k", [8, 31, 64, 257, 4096])
def test_level_sums_and_bisection(k):
    rng = Random(k)
    for b in [ceil(sqrt(k)), k, k*k] + [rng.randint(k, k*k) for _ in range(20)]:
        z = (b*k)**(1/3)
        g = 2**ceil(log2(z))
        assert k <= z*z*(1+1e-12)
        assert k/g+sqrt(b*k/g) <= 2.01*z
        cost = sum(k+sqrt(b*k*2**i) for i in range(g.bit_length()-1))
        assert cost <= z*z*(4+log2(g))
    assert 100*3*28*(1+2**-69)*2**(-70/3) < .25
    assert .51**(1/3)+.1 < 1


@pytest.mark.parametrize("k", [5, 8, 37, 131])
def test_rounded_frame_all_edit_directions(k):
    rng = Random(k)
    for _ in range(12):
        shape = tuple(sorted((rng.randint(1, k) for _ in range(k)), reverse=True))
        m = rng.randint(k, 3*k)
        g = 2**ceil(log2(sqrt(m)))
        path = binary_chain(shape, g)
        for i, base in enumerate(path):
            t = g if i == 0 else 2**int(log2(g-i))
            cur = list(base)+(k+m-len(base))*[0]
            for _ in range(m):
                row = rng.randrange(len(cur))
                cur[row] = max(0, cur[row]+rng.choice((-1, 1)))
            assert len(set(cur)) <= 6*(k/t+sqrt(m*k/t))


@pytest.mark.parametrize("k", [16, 256, 4096, 65536, 2**24])
def test_balanced_open_charge_including_repeated_actions(k):
    for j in (1, k**.5, k**(2/3), k**.8, k, k**1.25, k**1.5, k*k):
        m = max(k, j)
        target = m*sqrt(k)*j**.25
        if j < k**(2/3):
            assert m*j <= target
            continue
        assert min(k**(1/3)*m**(4/3), sqrt(k)*m**1.25) <= target*(1+1e-12)
        for i in range(int(log2(m))+1):
            for l in range(int(log2(j))+1):
                x, y = 2**i/sqrt(m), 2**l/sqrt(j)
                z = min(x/y, y/x)
                pairs = sqrt(m*j)*z
                if z <= sqrt(m/k)*j**(-.25):
                    assert k*pairs <= target*(1+1e-12)
                    continue
                g = 2**ceil(log2(sqrt(j)*z))
                assert 1 < g <= 2*k
                assert (k/g+sqrt(m*k/g))*pairs <= 2.01*target
                runs = min(x*sqrt(m)+y*sqrt(j), sqrt(m)/x+sqrt(j)/y)
                assert (k+sqrt(m*k*g))*runs <= 5*target
