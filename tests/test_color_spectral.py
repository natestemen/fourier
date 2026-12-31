"""Test the valid-image criterion and signed cut readout by physical subarrays."""

from collections import defaultdict

import numpy as np
import pytest

from experiments.collective_reset import _closed, _columns, _lengths, _margins
from experiments.colored_jm import descent, relabel


def _raising_gram(masks, rows, cols, blocks):
    """Gram of all simple raising operators on specified row/column blocks."""
    terms = {}
    for axis, first, stop in blocks:
        for root in range(first, stop - 1):
            for source, mask in enumerate(masks):
                for i in range(cols if axis == 'V' else rows):
                    x = root * cols + i if axis == 'V' else i * cols + root
                    y = x + (cols if axis == 'V' else 1)
                    if (mask >> x) & 1 or not (mask >> y) & 1:
                        continue
                    new = mask ^ (1 << x) ^ (1 << y)
                    inside = (mask & ((1 << y) - (2 << x))).bit_count()
                    key = axis, root, new
                    terms.setdefault(key, np.zeros(len(masks)))[source] += (-1)**inside
    terms = np.array(list(terms.values())).reshape(-1, len(masks))
    return terms.T @ terms


def _spectral_row_prefix(masks, rows, cols, stop):
    """Measure content sum on a prefix subarray independently of the full grid."""
    blocks = defaultdict(list)
    limit = 1 << (stop * cols)
    for i, mask in enumerate(masks):
        suffix, prefix = divmod(mask, limit)
        blocks[suffix, _margins(prefix, stop, cols)].append((i, prefix))
    result = np.zeros((len(masks), len(masks)))
    for (_, margins), entries in blocks.items():
        basis, labels, matrix = _closed(*margins)
        ics = [i for i, _ in entries]
        q = matrix[:, [basis.index(p) for _, p in entries]]
        result[np.ix_(ics, ics)] = (q.T * [_content_sum(t[cols]) for t in labels]) @ q
    return result


def _content_sum(shape):
    return sum(j-i for i, size in enumerate(shape) for j in range(size))


@pytest.mark.parametrize('mu,m', [((2, 1), 2), ((2,), 3), ((1, 1), 3)])
def test_cut_and_selected_interval_projector(mu, m):
    """Use the first V pair in the trivial line and the last H pair in sign."""
    a, r = mu[0], len(mu)
    p, q = a + m, r + m
    prefix = _columns(mu, a)
    masks, paths, grid = _closed(_lengths(prefix) + (1,) * m, mu + (1,) * m)
    labels, colored, descent_map = descent(mu, m)
    closed = np.stack([grid[paths.index(tuple(mu[:i] for i in range(r))
                                          + path + prefix[-2::-1])]
                       for path in labels], axis=1)
    gram = _raising_gram(masks, p, q, [('V', 0, a), ('H', 0, r)])
    eig, vecs = np.linalg.eigh(gram)
    high = vecs[:, eig < 1e-9]
    np.testing.assert_allclose(high @ high.T, closed @ closed.T, atol=1e-12, rtol=0)
    # The character-sector test is additional to the highest-prefix tests.
    gram += _raising_gram(masks, p, q, [('V', a, a+2), ('H', q-2, q)])
    eig, vecs = np.linalg.eigh(gram)
    high = vecs[:, eig < 1e-9]
    assert 0 < high.shape[1] < len(labels)
    projected = (descent_map + descent_map[relabel(colored, 0, 1, 'V')]) / 2
    projected = (projected - projected[relabel(colored, m-2, m-1, 'H')]) / 2
    target = closed @ (descent_map.T @ projected) @ closed.T
    np.testing.assert_allclose(high @ high.T, target, atol=1e-12, rtol=0)
    # The shape operator of the subarray acts by the requested path label.
    for size in range(1, m):
        obs = _spectral_row_prefix(masks, p, q, a + size)
        np.testing.assert_allclose(obs @ closed,
                                   closed * [_content_sum(t[-1-size]) for t in labels],
                                   atol=1e-12, rtol=0)


@pytest.mark.parametrize('k,t', [(3, 1), (2, 2)])
def test_reversed_grouped_sector(k, t):
    """Run the full adjacent-generator sum before projecting the final word."""
    from itertools import product
    from math import prod, sqrt

    from experiments.streaming_induction import tableaux

    def square_words(color):
        for tableau in tableaux((t,) * t):
            yield tuple((color, (k-1-2*color)*t + tableau[:j].count(i) + 1 - i)
                        for j, i in enumerate(tableau))

    length = t * t
    order = list(range(k * length))
    flips = []
    for color in reversed(range(k)):
        for index in range(color * length, (color+1) * length):
            pos = order.index(index)
            dest = (k-1-color)*length + index % length
            while pos > dest:
                flips.append(pos-1)
                order[pos-1], order[pos] = order[pos], order[pos-1]
                pos -= 1
    for blocks in product(*(square_words(c) for c in range(k))):
        state = {sum(blocks, ()): 1.}
        for pos in flips:
            update = defaultdict(float)
            for word, amp in state.items():
                diff = word[pos+1][1] - word[pos][1]
                update[word] += amp/diff
                if abs(diff) > 1:
                    swap = word[:pos] + (word[pos+1], word[pos]) + word[pos+2:]
                    update[swap] += amp*sqrt(1-1/diff**2)
            state = update
        reverse = sum(blocks[::-1], ())
        target = {word: amp for word, amp in state.items()
                  if [x[0] for x in word] == [x[0] for x in reverse]}
        assert target.keys() == {reverse}
        value = prod(sqrt(1-1/(x-y)**2) for a in range(k) for b in range(a+1, k)
                     for _, x in blocks[a] for _, y in blocks[b])
        assert abs(target[reverse] - value) < 1e-12
