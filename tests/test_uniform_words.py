"""Dense tests of the single balanced histogram with opaque copy registers.

Use tiny equal-frequency alphabets in the matrix tests. Generate only the
histogram sizes (not the exponentially many words) for the public schedule.
"""

from functools import lru_cache
from itertools import combinations, permutations, product
from math import isqrt, prod, sqrt

import numpy as np
import pytest

from experiments.blade_group import generators, shuffles, split_digits
from experiments.one_sided import decode, irreducible_frames, seeds
from experiments.pieri_stream import transpose
from experiments.seed_both import reference
from experiments.streaming_induction import partitions, shape_of_word, tableaux, young_generator


def parity(word):
    return (-1)**sum(x > y for j, x in enumerate(word) for y in word[j+1:])


@lru_cache(None)
def words(content):
    return tuple(sorted(set(permutations(content))))


def action(content):
    basis = words(content)
    for j in range(len(content)-1):
        op = np.zeros((len(basis),)*2)
        for k, w in enumerate(basis):
            x, y = w[j:j+2]
            t = w[:j] + (y, x) + w[j+2:]
            op[basis.index(t), k] = -1 if x == y and x < 0 else 1
        yield op


@lru_cache(None)
def frames(content):
    if len(content) == 1:
        return {(1,): np.ones((1, 1, 1), dtype=complex)}
    return irreducible_frames(len(content), tuple(action(content)), seed=815)


@lru_cache(None)
def prefix(content, uniform, extractor=frames):
    """Compress the physical, uniformly padded oracle to a prefix on its image."""
    assert len(set(uniform.count(x) for x in uniform)) == 1
    suffix = list(uniform)
    for c in content:
        suffix.remove(c)
    ids = [words(uniform).index(w+tuple(suffix)) for w in words(content)]
    groups = {}
    n = len(content)
    for shape, u in extractor(uniform).items():
        for tail in sorted({t[n:] for t in tableaux(shape)}):
            ix = [i for i, t in enumerate(tableaux(shape)) if t[n:] == tail]
            old = shape_of_word(tableaux(shape)[ix[0]][:n])
            ix.sort(key=lambda i: tableaux(old).index(tableaux(shape)[i][:n]))
            groups.setdefault(old, []).append(u[ix][:, :, ids])
    return {s: np.concatenate(v, axis=1) for s, v in groups.items()}


def reseed(shape, content, vector, known, oracle):
    """Run forward, transfer known carrier and invert, leaving just a word."""
    frame = oracle[shape]
    index = tableaux(shape).index(known)
    spectator = frame[index] @ vector
    assert abs(np.linalg.norm(spectator)-1) < 1e-11
    result = np.einsum('ice,c->ei', frame.conj(), spectator)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(len(frame)), atol=1e-11)
    for i, op in enumerate(action(content), 1):
        np.testing.assert_allclose(op @ result, result @ young_generator(shape, i), atol=1e-11)
    return result


def single_sign(shape, sign, offset=0):
    """Positive row letters read by columns, or negative column letters by rows."""
    runs = transpose(shape) if sign > 0 else shape
    terms = {}
    for blocks in product(*(permutations(range(1, r+1)) for r in runs)):
        w = tuple(sign*(offset+i) for block in blocks for i in block)
        terms[w] = prod(map(parity, blocks)) if sign > 0 else 1
    content = tuple(sorted(next(iter(terms))))
    vec = np.array([terms.get(t, 0.) for t in words(content)])/sqrt(len(terms))
    return content, vec


def mixed(shape, cut, oracle=frames, offset=0):
    """Assemble the column-reading seed by the minimum-shape shuffle."""
    a, b = shape[:cut], shape[cut:]
    ca, va = single_sign(a, 1, offset)
    cb, vb = single_sign(b, -1, offset)
    if b:
        vb = reseed(b, cb, vb, seeds(b)[0], oracle(cb))[:, tableaux(b).index(seeds(b)[1])]
    dst = tuple(sorted(ca+cb))
    cols = tuple(tuple(combinations(range(h), max(0, h-cut))) for h in transpose(shape))
    out = np.zeros(len(words(dst)), dtype=complex)
    for choices in product(*cols):
        flags = tuple(int(t in keep) for keep, h in zip(choices, transpose(shape), strict=True)
                      for t in range(h))
        for (x, s), (y, t) in product(zip(words(ca), va), zip(words(cb), vb)):
            pointers = iter(x), iter(y)
            w = tuple(next(pointers[f]) for f in flags)
            out[words(dst).index(w)] += parity(flags)*s*t
    out /= sqrt(prod(map(len, cols)))
    # Global inter-column inversions are constant across these allocations.
    return dst, reseed(shape, dst, out, seeds(shape)[1], oracle(dst))


def merge(a, b, oracle=frames, cut=1):
    ca, va = mixed(a, cut, oracle)
    cb, vb = mixed(b, cut, oracle, offset=2)
    content = tuple(sorted(ca+cb))
    embed = []
    for slots in shuffles(sum(a), sum(b)):
        columns = []
        for x, y in product(words(ca), words(cb)):
            i, j = iter(x), iter(y)
            w = tuple(next(j) if s in slots else next(i) for s in range(len(content)))
            columns.append(words(content).index(w))
        embed.append(np.eye(len(words(content)))[:, columns] @ np.kron(va, vb))
    embed = np.column_stack(embed)
    return {s: f @ embed for s, f in oracle(content).items() if np.linalg.norm(f @ embed) > 1e-10}


@pytest.mark.parametrize('shape,cut', [
    ((2, 2), 1), ((2, 2, 1), 1), ((3, 2, 1), 1), ((2, 2, 2), 1), ((2, 1, 1), 2),
])
def test_mixed_copy_in_equal_frequency_prefix(shape, cut):
    # Exercise a physical equal-count pad where the full eigensolver fits.
    ca, _ = single_sign(shape[:cut], 1)
    cb, _ = single_sign(shape[cut:], -1)
    r = max((ca+cb).count(x) for x in set(ca+cb))
    uniform = tuple(sorted(set(ca+cb)))*r
    if len(uniform) <= 6:
        mixed(shape, cut, lambda c: prefix(c, uniform))
    else:
        mixed(shape, cut)


@pytest.mark.parametrize('a,b', [((2, 1), (2, 1)), ((2, 2), (2,)), ((1, 1), (1,))])
def test_unknown_multiplicity_merge_and_one_real_padded_call(a, b):
    if sum(a+b) == 3:
        result = merge(a, b, lambda c: prefix(c, (-1, 1, 3)*2))
    else:
        result = merge(a, b)
    isometry = np.vstack([u.reshape(-1, u.shape[-1]) for u in result.values()])
    np.testing.assert_allclose(isometry.conj().T @ isometry, np.eye(isometry.shape[1]), atol=1e-11)
    for s, u in result.items():
        for j, op in enumerate(generators(a, b), 1):
            want = np.einsum('ij,jab->iab', young_generator(s, j), u)
            np.testing.assert_allclose(u @ op, want, atol=1e-11)
    if a == b:
        assert np.linalg.matrix_rank(result[(3, 2, 1)][0], tol=1e-9) == 2


@pytest.mark.parametrize('negative', [False, True])
def test_equal_subletter_shuffle_requires_negative_parity(negative):
    coarse = ((-1 if negative else 1),)*3 + (2,)
    fine = ((-1 if negative else 1),)*2 + ((-3 if negative else 3), 2)
    lift = np.zeros((len(words(fine)), len(words(coarse))))
    unsigned = lift.copy()
    for i, w in enumerate(words(fine)):
        subword = tuple(abs(x) for x in w if x != 2)
        j = words(coarse).index(tuple(x if x == 2 else coarse[0] for x in w))
        unsigned[i, j] = 1/sqrt(3)
        lift[i, j] = (parity(subword) if negative else 1)/sqrt(3)
    np.testing.assert_allclose(lift.T @ lift, np.eye(4), atol=1e-13)
    errs = []
    for a, b in zip(action(coarse), action(fine), strict=True):
        np.testing.assert_allclose(b @ lift, lift @ a, atol=1e-13)
        errs.append(np.linalg.norm(b @ unsigned-unsigned @ a))
    assert (max(errs) > 1e-3) == negative


@lru_cache(None)
def recursive(n, uniform=None, extractor=frames):
    if n == 1:
        return {(1,): np.ones((1, 1, 1), dtype=complex)}
    a, b = (n+1)//2, n//2
    left, right = tuple(permutations(range(a))), tuple(permutations(range(b)))
    digits = [split_digits(g, tuple(range(1, n, 2))) for g in permutations(range(n))]
    x = [shuffles(a, b).index(t[0]) for t in digits]
    i, j = [left.index(t[1]) for t in digits], [right.index(t[2]) for t in digits]
    blocks = {}
    oracle = extractor if uniform is None else lambda c: prefix(c, uniform, extractor)
    for mu, u in recursive(a, uniform, extractor).items():
        for nu, v in recursive(b, uniform, extractor).items():
            for s, h in merge(mu, nu, oracle).items():
                z = h.reshape(len(h), h.shape[1], -1, len(u), len(v))
                data = np.einsum('ijgab,acg,bdg->ijcdg', z[:, :, x], u[:, :, i], v[:, :, j])
                blocks.setdefault(s, []).append(data.reshape(len(h), -1, len(x)))
    return {s: np.concatenate(v, axis=1) for s, v in blocks.items()}


@pytest.mark.parametrize('n', [2, 3, 4, 5])
def test_full_seed_decoder(n):
    np.testing.assert_allclose(decode(n, recursive(n)), reference(n), atol=1e-11)


def test_one_actual_histogram_for_all_nodes_and_summands():
    # Three available colors suffice at these tiny sizes, including
    # both possible shapes of the size-two child at the root.
    full = recursive(3, (-1, 1, 3)*2)
    np.testing.assert_allclose(decode(3, full), reference(3), atol=1e-11)


def test_color_slots():
    for n in range(1, 31):
        k = isqrt(n-1)+1
        for part in partitions(n):
            for t in range(1, k+1):
                pos = sum((x+t-1)//t for x in part[:k])
                neg = sum((x+t-1)//t for x in transpose(part[k:]))
                assert pos <= k+n//t and neg <= k+n//t


def mask_data(word):
    letters = tuple(abs(x) for x in word)
    mask = tuple(i for i, x in enumerate(word) if x < 0)
    return letters, mask, parity(tuple(letters[i] for i in mask))


@pytest.mark.parametrize('p,t', [(2, 2), (3, 1)])
def test_unsigned_word_and_exterior_mask(p, t):
    uniform = tuple(range(1, p+1))*t + tuple(range(-p, 0))*t
    for w in words(uniform):
        a, flags, u = mask_data(w)
        assert tuple(-x if i in flags else x for i, x in enumerate(a)) == w
        for j, (x, y) in enumerate(zip(w, w[1:])):
            b, target, v = mask_data(w[:j]+(y, x)+w[j+2:])
            assert b == a[:j]+(a[j+1], a[j])+a[j+2:]
            swap = {j: j+1, j+1: j}
            assert target == tuple(sorted(swap.get(i, i) for i in flags))
            assert u*(-1 if x < 0 and y < 0 else 1) == v*(-1 if x == y < 0 else 1)


def combine_mask(current, ids, wedge):
    from experiments.phase_branches import opaque_wedge_frame
    from experiments.one_sided import slice_cg

    output = {}
    for old, v in current.items():
        n = sum(old)
        cg = opaque_wedge_frame(old) if wedge else slice_cg(n, old)
        for shape, f in cg.items():
            op = f.reshape(len(f), f.shape[1], len(v), -1)
            data = np.einsum('abcg,cdg->abdg', op[:, :, :, ids], v)
            output.setdefault(shape, []).append(data.reshape(len(f), -1, len(ids)))
    return {s: np.concatenate(entries, axis=1) for s, entries in output.items()}


def test_two_masks_expose_both_indices_with_unrestricted_final_height():
    # All four names occur once, so this tiny test is the regular module.
    data = [mask_data(w) for w in words((-2, -1, 1, 2))]
    pairs = tuple(combinations(range(4), 2))
    bits = [pairs.index(tuple(i for i, x in enumerate(a) if x == 2)) for a, _, _ in data]
    signs = [pairs.index(mask) for _, mask, _ in data]
    phase = np.array([u for _, _, u in data])
    partial = combine_mask({(4,): phase[None, None]}, bits, False)
    assert max(map(len, partial)) == 2
    full = combine_mask(partial, signs, True)
    assert (1, 1, 1, 1) in full
    # A word lists the preimage labels by position, hence starts in inverse order.
    group = tuple(permutations(range(4)))
    inv = [group.index(tuple(np.argsort(g))) for g in group]
    full = {shape: f[:, :, inv] for shape, f in full.items()}
    np.testing.assert_allclose(decode(4, full), reference(4), atol=1e-11)


def test_two_corner_padding():
    from experiments.one_sided import pad

    for k in range(1, 17):
        n, p = 6*k*k, 3*k
        a = tuple(n >> (i.bit_length()-1) for i in range(1, p+1))
        m = max(sum(a), 2*n+n//2)
        a = (a[0]+m-sum(a),)+a[1:]
        b = (n, n)+(1,)*(m-2*n)
        assert sum(a) == sum(b) == m and len(a) == p and len(set(b)) == 2
        assert len(set(a)) <= p.bit_length()
        assert all(i*x >= n-n % i for i, x in enumerate(a, 1))
        for s in ((n,), (n//2, n//2), (n//2+1,)+(1,)*(n//2-1), (n//2,)+(1,)*(n//2)):
            assert len(s) <= len(b) and all(x <= y for x, y in zip(s, b))
        if k == 1:
            for part in partitions(n):
                shape = tuple(part)
                for outer in ([a] if len(shape) <= p else [])+([b] if len(shape) <= 2 else []):
                    for t in tableaux(shape):
                        output = pad(shape, outer, t)
                        assert output[:n] == t and shape_of_word(output) == outer


def cut_profile(part, d, t, refill=False):
    """Least column budget after giving a child u positive names."""
    h = d+1
    lower = [h]*h

    def price(lengths):
        if refill:
            return max(len(lengths), (sum(lengths)+t-1)//t)
        return sum((x+t-1)//t for x in lengths)

    for r in range(min(len(part), d)+1):
        u = price(part[:r])
        if u > d:
            break
        lower[u] = min(lower[u], price(transpose(part[r:])))
    return tuple(np.minimum.accumulate(lower))


@pytest.mark.parametrize('d', range(1, 9))
def test_joint_cut_area(d):
    for s in range(1, min((d+1)**2, 29)):
        for part in partitions(s):
            assert sum(cut_profile(part, d, 2*d+1)) <= s


@pytest.mark.parametrize('d', range(3, 25))
def test_uniform_cap_tight_for_separate_row_refinement(d):
    h = d+1
    m = h*h-1
    boxes = m//2-(2*h-1)
    tau = tuple(min(h, max(0, boxes-i*h)) for i in range(h-2))
    left = (2*h-1,)+tuple(x for x in tau if x)
    right = tuple(h-x for x in reversed(tau) if x < h)
    assert sum(left) == m//2 and sum(right) == m-m//2
    for t in (2*d, 2*d+1):
        x = cut_profile(left, d, t)
        y = cut_profile(right, d, t)
        assert (min(a+b for a, b in zip(x, reversed(y))) <= d) == (t == 2*d+1)


@pytest.mark.parametrize('p', range(3, 10))
def test_refilled_cut_area(p):
    h = p+1
    for s in range(1, min((p-1)**2, 29)):
        for part in partitions(s):
            assert sum(cut_profile(part, p, h, refill=True)) <= s+2*(h-1)
    assert (p-1)**2-1+4*(h-1) < h*h


def test_one_physical_pulse_program_for_every_call():
    from experiments.content_pulses import word_extractor

    # Compress zero directions of the physical word for the dense test only.
    # Use the very same copy isometry at every tableau and verify no loss.
    uniform = (-1, 1, 3)*2
    physical = {}
    for shape, f in word_extractor(uniform).items():
        u, s, _ = np.linalg.svd(f[0])
        basis = u[:, s > 1e-10]
        physical[shape] = basis.conj().T @ f
        np.testing.assert_allclose(basis @ physical[shape], f, atol=1e-11)

    def only_fixed_histogram(content):
        assert content == uniform
        return physical

    full = recursive(3, uniform, only_fixed_histogram)
    np.testing.assert_allclose(decode(3, full), reference(3), atol=1e-11)
