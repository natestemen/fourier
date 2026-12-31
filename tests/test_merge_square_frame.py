"""Physical stars and the two commuting actions in square-frame coordinates."""
from collections import Counter
from itertools import combinations, permutations, product

import numpy as np
import pytest

from experiments import hecke_barrier as hb


def _check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0.)


def _records(k):
    return list(product(permutations(range(k)), product((0, 1), repeat=k)))


def _swap(records, i, j):
    i, j = sorted((i, j))
    ids = {x: r for r, x in enumerate(records)}
    rows = [ids[hb.swap(p, i, j), hb.swap(h, i, j)] for p, h in records]
    return np.eye(len(records))[rows]


def _function(matrix, f):
    _check(matrix, matrix.T)
    values, vectors = np.linalg.eigh(matrix)
    return (vectors*f(values)) @ vectors.T


def _star(records, q, i):
    ids = {x: r for r, x in enumerate(records)}
    flip = np.zeros((len(records),)*2)
    star = np.zeros_like(flip)
    for col, (p, h) in enumerate(records):
        flipped = h[:i] + (1-h[i],) + h[i+1:]
        flip[ids[p, flipped], col] = 1
        for j, hole in enumerate(h):
            if hole and j != i:
                swapped = hb.swap(p, min(i, j), max(i, j))
                star[ids[swapped, h], col] += 1
    z = np.diag([1-2*h[i] for _, h in records])
    return z @ star + flip @ _function(star, lambda x: np.sqrt(
        np.where(np.abs(x) < q-1e-10, q*q-x*x, 0.)))


def _raw_square(k):
    records = _records(k)
    words = list(permutations(range(4+k)))
    ids = {w: i for i, w in enumerate(words)}
    labels = [(p, q) for a in hb.shapes(4) for p in hb.tableaux(a) for q in hb.tableaux(a)]
    p, q = hb.tableaux((2, 2))
    ordinary = hb.fourier(4, 0.)[labels.index((p, q))]
    raw = np.zeros((len(words), len(records)))
    for col, (pi, mask) in enumerate(records):
        holes = [4+i for i, h in enumerate(mask) if h]
        for w, amplitude in zip(permutations(range(4)), ordinary, strict=True):
            start = w + tuple(4+x for x in pi)
            for slots in permutations(range(4), len(holes)):
                moved = start
                for a, b in zip(slots, holes, strict=True):
                    moved = hb.swap(moved, a, b)
                raw[ids[moved], col] += amplitude
    return records, words, ids, p, q, raw


@pytest.fixture(scope="module")
def six_letter_frame():
    records, words, ids, p, q, raw = _raw_square(2)
    norms2 = [(1, 4, 12)[sum(h)] for _, h in records]
    _check(raw.T @ raw, np.diag(norms2))
    frame = raw / np.sqrt(norms2)
    return records, words, ids, p, q, frame


def test_two_marks_against_literal_six_letter_swaps(six_letter_frame):
    records, words, ids, _, _, frame = six_letter_frame
    for i in range(2):
        physical = sum(frame[[ids[hb.swap(w, a, 4+i)] for w in words]] for a in range(4))
        _check(physical, frame @ _star(records, 2, i))


def test_seven_letter_boundary_of_square_support():
    # At three holes both (3) and (1,1,1) have zero Gram eigenvalue.
    records, words, ids, _, _, raw = _raw_square(3)
    row = np.array([int(sum(h) == 3) for _, h in records])
    col = row * np.array([(-1)**sum(x > y for x, y in combinations(pi, 2))
                          for pi, _ in records])
    keep = np.eye(len(records)) - (np.outer(row, row)+np.outer(col, col))/6
    norms2 = [(1, 4, 12, 36)[sum(h)] for _, h in records]
    frame = raw / np.sqrt(norms2)
    _check(frame.T @ frame, keep)
    for i in range(3):
        star = _star(records, 2, i)
        _check(keep @ star, star @ keep)
        physical = sum(frame[[ids[hb.swap(w, a, 4+i)] for w in words]] for a in range(4))
        _check(physical, frame @ star)


def test_pullback_of_both_marked_swaps(six_letter_frame):
    """Build the full interleaving directly from F_6, with unequal prefixes."""
    records, _, _, p, q, frame = six_letter_frame
    labels = [(a, b) for t in hb.shapes(6) for a in hb.tableaux(t) for b in hb.tableaux(t)]
    full = hb.fourier(6, 0.)
    basis = np.zeros((8, 8))
    for h in range(3):
        masks = [x for x in product((0, 1), repeat=2) if sum(x) == h]
        for red, blue in product(hb.shapes(h), hb.shapes(2-h)):
            paths = dict(zip(masks[::-1], _shuffles(hb.tableaux(red)[0],
                                                   hb.tableaux(blue)[0], 2), strict=True))
            for source, target in product(masks, repeat=2):
                u = np.zeros(8)
                for j, (pi, mask) in enumerate(records):
                    if mask == source and tuple(target[i] for i in pi) == mask:
                        odd = pi == (1, 0) and (1, 1) in (red, blue)
                        u[j] = -1 if odd else 1
                u /= np.linalg.norm(u)
                row = labels.index((p+paths[target], q+paths[source]))
                column = frame.T @ full[row]
                # The identity with no holes fixes the arm signs.
                if source == target:
                    shape = tuple((p+paths[target]).count(i) for i in range(1, 3+len(red)))
                    _check(column[0], np.sqrt(hb.trace_weight(shape, 0.) /
                                              hb.trace_weight((2, 2), 0.)))
                basis += np.outer(column, u)
    eye = np.eye(8)
    _check(basis.T @ basis, eye)
    # Both the source and target actions have the same positive mixed entry.
    swap = _swap(records, 0, 1)
    diag = np.diag([(h[0]-h[1])/4 for _, h in records])
    mixed = diag + np.sqrt(eye-diag @ diag) @ swap
    inv = eye[[records.index((pi, tuple(h[i] for i in pi))) for pi, h in records]]
    for axis in (eye, inv):
        _check(basis.T @ axis @ swap @ axis @ basis, axis @ mixed @ axis)


@pytest.mark.parametrize("q", [3., 4.25, 10.])
def test_three_mark_normalized_actions(q):
    records = _records(3)
    eye = np.eye(len(records))
    y = [_star(records, q, i) + sum(_swap(records, j, i) for j in range(i))
         for i in range(3)]
    for a, b in combinations(y, 2):
        _check(a @ b, b @ a)
    z = [_function(a, np.sign) for a in y]
    for sign in z:
        _check(sign @ sign, eye)
    t = []
    for i in range(2):
        swap = _swap(records, i, i+1)
        d = (eye-z[i] @ z[i+1]) @ np.linalg.inv(y[i+1]-y[i])/2
        move = (swap-d) @ _function(eye-d @ d, lambda x: 1/np.sqrt(x))
        _check(move.T, move)
        _check(move @ move, eye)
        _check(move @ z[i] @ move, z[i+1])
        t.append(move)
    _check(t[0] @ t[1] @ t[0], t[1] @ t[0] @ t[1])

    ids = {x: r for r, x in enumerate(records)}
    rows = []
    for p, h in records:
        inverse = tuple(p.index(i) for i in range(3))
        rows.append(ids[inverse, tuple(h[i] for i in inverse)])
    inv = eye[rows]
    _check(inv @ inv, eye)
    for a, right in product(t+z, repeat=2):
        left = inv @ a @ inv
        _check(left @ right, right @ left)


def _arm_path(word, q):
    from test_hecke_crystal import _rsk

    m = q*q
    suffix = [x for x in word if x >= m]
    high = [x for x in word[:m] if x >= m]
    blue = [x for x in word[m:] if x >= m]
    result = [None] * len(suffix)
    for letters, offset in ((high, q), (blue, 0)):
        ordered = sorted(letters)
        p, _ = _rsk(tuple(ordered.index(x) for x in letters))
        for x, row in zip(ordered, p, strict=True):
            result[x-m] = row+offset
    return tuple(result)


def _shuffles(red, blue, q):
    for slots in combinations(range(len(blue)+len(red)), len(red)):
        a, b = iter(red), iter(blue)
        yield tuple(q+next(a) if i in slots else next(b) for i in range(len(blue)+len(red)))


@pytest.mark.parametrize("q,k", [(2, 2), (3, 3), (6, 6)])
def test_both_classical_arm_paths(q, k):
    from test_hecke_crystal import _inverse_scan, _rsk

    # Exhaust all pairs with square prefixes for q=2. The last case
    # has two copies of (3,2,1) from (2,1) times (2,1).
    if q == 2:
        prefixes = hb.tableaux((q,)*q)
    else:
        prefixes = [tuple(x for x in range(1, q+1) for _ in range(q)),
                    tuple(range(1, q+1))*q]
    rng = np.random.default_rng(91)
    for h in range(k+1):
        shapes = product(hb.shapes(h), hb.shapes(k-h)) if k != 6 else (
            [((2, 1), (2, 1))] if h == 3 else [])
        for red, blue in shapes:
            paths = [p + arm for p in prefixes
                     for r, b in product(hb.tableaux(red), hb.tableaux(blue))
                     for arm in _shuffles(r, b, q)]
            pairs = product(paths, repeat=2) if q == 2 else (
                (paths[i], paths[j]) for i, j in rng.integers(len(paths), size=(80, 2)))
            for p, t in pairs:
                word = _inverse_scan(p, t)
                assert _rsk(word) == (p, t)
                inverse = tuple(word.index(i) for i in range(len(word)))
                assert p[q*q:] == _arm_path(word, q)
                assert t[q*q:] == _arm_path(inverse, q)


@pytest.mark.parametrize("q,k", [(2, 2), (3, 3), (5, 4)])
def test_two_arm_hook_ratio(q, k):
    from experiments.merge_limit import density

    for h in range(k+1):
        for red, blue in product(hb.shapes(h), hb.shapes(k-h)):
            total = tuple(q+(blue[i] if i < len(blue) else 0) for i in range(q)) + red
            ratio = density(red) * density(blue)
            for part, side in ((blue, 1), (red, -1)):
                for i, size in enumerate(part):
                    for j in range(size):
                        x = side * (j-i)
                        ratio *= (q+x)/(2*q+x)
            for i, a in enumerate(blue):
                for j in range(max(red, default=0)):
                    b = sum(x > j for x in red)
                    h0 = 2*q-i-j-1
                    ratio *= (h0+a)*(h0+b)/(h0*(h0+a+b))
            assert ratio == pytest.approx(density(total)/density((q,)*q), rel=2e-13)


def _trees(n, tree=(), available=()):
    """Preorder with an ordered sequence of children at each parent slot."""
    if n == 0:
        yield tree
        return
    for d in range(1, n+1):
        if not tree:
            yield from _trees(n-d, ((d, -1, -1, -1),), ((0, 0),))
            continue
        for i, (parent, low) in enumerate(available):
            for a in range(low, tree[parent][0]+1):
                stack = available[:i]+((parent, a), (len(tree), 0))
                for b in range(d+1):
                    yield from _trees(n-d, tree+((d, parent, a, b),), stack)


def _first_overlap(nodes, order, by_time, i):
    for j in by_time:
        if order[j] >= order[i]:
            break
        for a, x in enumerate(nodes[j]):
            if x in nodes[i]:
                return j, a, nodes[i].index(x)
    return None


def _tree_histories(n, k, events):
    # Event names are a pair of anchors for a crossing and one for a flip.
    # The remaining slots are independent averaged names, including repeats.
    schedule = {e: j for j, e in enumerate(events)}
    for tree in _trees(n):
        arities = list(product((1, 2), repeat=len(tree)))
        for names in product(range(k), repeat=n+1):
            free = iter(names)
            nodes = []
            for d, parent, a, b in tree:
                nodes.append(tuple(nodes[parent][a] if i == b else next(free)
                                   for i in range(d+1)))
            for sizes in arities:
                order = [schedule.get(x[:r], -1) for x, r in zip(nodes, sizes, strict=True)]
                if -1 in order or len(set(order)) != len(order) or order[0] != min(order):
                    continue
                # Pack the event id into the history, not the support.
                by_time = sorted(range(len(nodes)), key=order.__getitem__)
                previous = {}
                for i in range(1, len(nodes)):
                    _, parent, a, b = tree[i]
                    if order[i] <= previous.get((parent, a), -1):
                        break
                    previous[parent, a] = order[i]
                    if _first_overlap(nodes, order, by_time, i) != (parent, a, b):
                        break
                else:
                    yield tuple((order[j], nodes[j]) for j in by_time)


def _direct_histories(n, k, events, start=0, history=()):
    if n == 0:
        yield history
        return
    for j in range(start, len(events)):
        for d in range(1, n+1):
            for extra in product(range(k), repeat=d+1-len(events[j])):
                node = events[j]+extra
                if history and not any(set(v).intersection(node) for _, v in history):
                    continue
                yield from _direct_histories(n-d, k, events, j+1, history+((j, node),))


@pytest.mark.parametrize("n,k", [(3, 3), (4, 2)])
def test_tree_sampler_counts_every_chronological_term_once(n, k):
    events = list(combinations(range(k), 2)) + [(j,) for j in range(k)]
    direct = Counter(_direct_histories(n, k, events))
    assert set(direct.values()) == {1}
    assert Counter(_tree_histories(n, k, events)) == direct


def test_tree_completion_counts():
    # Nonroot trees have d+1 choices for the incoming slot. Every slot
    # has a sequence of these trees, so its series S satisfies S=1+FS.
    n = 6
    incoming = [0]
    sequence = [1]
    for r in range(1, n+1):
        power = sequence
        root_count = child_count = 0
        for d in range(1, r+1):
            power = np.convolve(power, sequence)[:r]
            root_count += power[r-d]
            child_count += (d+1)*power[r-d]
        incoming.append(child_count)
        sequence.append(sum(incoming[j]*sequence[r-j] for j in range(1, r+1)))
        assert root_count == sum(1 for _ in _trees(r))
