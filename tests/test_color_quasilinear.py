"""Small signed-word resets with random copy gauges and one root calibration."""

from itertools import permutations, product
from math import isqrt, sqrt

import numpy as np

from experiments.blade_group import split_digits
from experiments.hook_recursion import inverse, seed
from experiments.one_sided import decode, irreducible_frames, pad
from experiments.seed_both import reference
from experiments.streaming_induction import tableaux


def test_public_envelope_and_histogram_caps():
    for n in range(2, 1001):
        level = (n-1).bit_length()
        s = 1 << level
        roof = [s >> (i.bit_length()-1) for i in range(1, s+1)]
        d = isqrt(n-1)+1
        p = 1 << ((level+1)//2)
        assert sum(roof) == s*level+1
        assert len(set(roof)) == level+1
        assert all(i*x >= n for i, x in enumerate(roof, 1))
        assert p <= 2*d and (p == s or roof[p] <= p)
        assert p+n//d <= 3*d
        assert 2*(isqrt(n//2-1)+isqrt((n-1)//2)+2) <= 4*d


def _words(m, rank):
    names = tuple(j for j in range(-rank, rank+1) if j)
    return tuple(w for w in product(names, repeat=m) if max(map(w.count, w)) <= 2)


def _frames(basis, rng_seed):
    """Arbitrary phases and mixtures across input histograms in every copy."""
    m = len(basis[0])
    generators = []
    for i in range(m-1):
        op = np.zeros((len(basis), len(basis)))
        for j, word in enumerate(basis):
            x, y = word[i:i+2]
            swapped = word[:i]+(y, x)+word[i+2:]
            op[basis.index(swapped), j] = -1 if x == y and x < 0 else 1
        generators.append(op)
    return irreducible_frames(m, generators, seed=rng_seed)


def _prefix_lift(shape, basis):
    """Actual inverse word columns of a smaller covering shape for S_3."""
    roof = (3, 1, 1)
    runs, copy, _, _ = seed(roof, 1, 1)
    result = np.zeros((len(basis), 8, len(tableaux(shape))))
    for j, p in enumerate(tableaux(shape)):
        for w, amp in inverse(runs, copy, pad(shape, roof, p)).items():
            u = tuple(1-2*x for x in w[:3])
            tail = 2*w[3]+w[4]
            if len(set(u)) == 1:
                # Split three equal names into two and one. The high
                # subletter's inversions supply the negative-name sign.
                for i in range(3):
                    v = u[:i]+(2*u[i],)+u[i+1:]
                    result[basis.index(v), tail, j] += amp*u[i]**(2-i)/sqrt(3)
            else:
                result[basis.index(u), tail, j] += amp
    return result


def test_physical_word_tree_and_root_swap():
    # Two leaves, signed reset to one name of each sign, and a third leaf.
    child_in = _words(2, 2)
    child_out = _words(2, 1)
    child = _frames(child_in, 77)
    child_code = _frames(child_out, 55)
    cols = [child_in.index(w) for w in permutations((1, 2))]
    child_map = np.concatenate([
        np.einsum("iw,ihg->whg", child_code[lam][:, 0, :].conj(), v[:, :, cols])
        for lam, v in child.items()
    ], axis=1)
    root = _words(3, 2)
    incoming = np.zeros((len(root), child_map.shape[1], 6), dtype=complex)
    for j, g in enumerate(permutations(range(3))):
        (slot,), rank, _ = split_digits(g, (2,))
        for i, pair in enumerate(child_out):
            w = pair[:slot]+(2,)+pair[slot:]
            incoming[root.index(w), :, j] = child_map[i, :, rank[0]]

    # Keep the history, explicitly swap the two physical words, and
    # unprepare the reference prefix including its entangled suffix.
    output = {}
    codes = _frames(root, 122)
    for shape, f in _frames(root, 181).items():
        e = codes[shape][:, 0, :].conj().T
        r = np.einsum("wi,ihv->whv", e, f)
        calibration = np.einsum("whv,vtj->whtj", r, _prefix_lift(shape, root))
        np.testing.assert_allclose(
            np.einsum("whtj,whtk->jk", calibration.conj(), calibration),
            np.eye(len(f)), atol=1.e-12)
        swap = np.einsum("zhtj,wht->jwz", calibration.conj(), calibration[..., 0])
        np.testing.assert_allclose(np.einsum("jwz,zk->jwk", swap, e),
                                   np.einsum("jk,w->jwk", np.eye(len(f)), e[:, 0]),
                                   atol=1.e-12)
        data = np.einsum("whv,vag->whag", r, incoming)
        result = np.einsum("jwz,zhag->jwhag", swap, data)
        output[shape] = result.reshape(len(f), -1, 6)
    np.testing.assert_allclose(decode(3, output), reference(3), atol=2.e-12)
