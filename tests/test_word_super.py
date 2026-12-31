"""Small exact-space checks of homogeneous word turns and highest-block splits."""
from collections import defaultdict
from itertools import permutations

import pytest

from experiments.hook_recursion import forward, inverse
from experiments.pieri_stream import transpose
from experiments.streaming_induction import tableaux
from experiments.word_super import highest, overlap, recover_history, turn


@pytest.mark.parametrize("shape,names,w", [
    ((2, 1), 4, 2), ((2, 2), 3, 2), ((2, 1, 1), 4, 2), ((3, 1), 4, 3),
    ((1, 1, 1), 3, 1),
])
@pytest.mark.parametrize("sign", [1, -1])
def test_turn_all_tableaux(shape, names, w, sign):
    target = shape if sign == 1 else transpose(shape)
    reference = None
    for p in tableaux(target):
        source = highest(target, p, sign)
        result = turn(source, names, w, sign)
        h = recover_history(result, highest(target, p, -sign))
        assert abs(overlap(result, result)-1) < 2.e-12
        assert abs(overlap(h, h)-1) < 2.e-12
        if reference is None:
            reference = h
        assert abs(overlap(h, reference)-1) < 2.e-12


@pytest.mark.parametrize("sign", [1, -1])
def test_turn_opaque_copies_and_uniform_action(sign):
    names = 3
    runs = ((1, sign),)*names
    shape = (2, 1)
    chains = {chain for word in permutations(range(names))
              for chain, _ in forward(word, (sign,)*names) if chain[-1] == shape}
    assert len(chains) == 2
    histories = []
    for chain in chains:
        row = []
        for p in tableaux(shape):
            result = turn(inverse(runs, chain, p), names, 2, sign)
            h = recover_history(result, highest(shape, p, -sign))
            assert abs(overlap(h, h)-1) < 1.e-12
            row.append(h)
        assert abs(overlap(*row)-1) < 1.e-12
        histories.append(row[0])
    assert abs(overlap(*histories)) < 1.e-12


@pytest.mark.parametrize("shape,cut", [((2, 2, 1), 1), ((3, 1, 1), 1), ((2, 1, 1), 2)])
@pytest.mark.parametrize("sign", [1, -1])
def test_selected_highest_subword(shape, cut, sign):
    source_type = shape if sign == 1 else transpose(shape)
    tail_type = shape[cut:] if sign == 1 else transpose(shape[cut:])
    for p in tableaux(source_type):
        groups = defaultdict(dict)
        for x, a in highest(source_type, p, sign).items():
            completion = tuple(k if k < cut else -1 for k in x)
            tail = tuple(k-cut for k in x if k >= cut)
            groups[completion][tail] = a
        for tail in groups.values():
            total = sum(overlap(tail, highest(tail_type, v, sign))**2
                        for v in tableaux(tail_type))
            assert abs(total-overlap(tail, tail)) < 2.e-12
