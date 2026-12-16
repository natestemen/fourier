"""Tiny exhaustive checks of window boundary bijections, seams and signs."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from streaming_induction import (  # noqa: E402
    STAR, evolve, initial_state, partitions, reference_a, removable_rows,
    remove_row, shape_of_word, tableaux,
)
from window_ports import (  # noqa: E402
    Boundary, Vertex, decode_input, decode_output, encode_input, encode_output,
    input_ports, output_ports, scatter, unwire, vertex_shape, vertices, wire,
)


def subshapes(R):
    seen = {R}
    pending = [R]
    while pending:
        shape = pending.pop()
        for y in removable_rows(shape):
            smaller = remove_row(shape, y)
            if smaller not in seen:
                seen.add(smaller)
                pending.append(smaller)
    return seen


@pytest.mark.parametrize("n", range(7))
def test_port_partition_and_internal_bijection(n):
    for shape in partitions(n):
        R = tuple(shape)
        for S in subshapes(R):
            nodes = set(vertices(S, R))
            assert nodes
            starts, ends = set(), set()
            for v in nodes:
                rows, cols, _ = reference_a(vertex_shape(S, v))
                ext, internal = input_ports(S, v)
                assert ext[0] == STAR
                assert sorted(ext + internal) == list(cols)
                assert all(unwire(S, v, y) is None for y in ext)
                starts.update((v, y) for y in ext)
                for y in internal:
                    prev, x = unwire(S, v, y)
                    assert prev in nodes and prev.t < v.t
                    assert x in output_ports(S, prev)[1]
                    assert wire(prev, x) == (v, y)
                ext, internal = output_ports(S, v)
                assert sorted(ext + internal) == list(rows)
                assert all(wire(v, x) is None for x in ext)
                ends.update((v, x) for x in ext)
                for x in internal:
                    nxt, y = wire(v, x)
                    assert nxt in nodes and v.t < nxt.t
                    assert y in input_ports(S, nxt)[1]
                    assert unwire(S, nxt, y) == (v, x)
            assert len(starts) == len(ends)


def test_wire_changes_skew_path_and_stops_at_first_match():
    v = Vertex(1, (1, 1, 2, 1, 2))
    dest = Vertex(3, (1, 2, 1, 1, 2))
    assert wire(v, 2) == (dest, 2)
    assert unwire((), dest, 2) == (v, 2)


def test_network_includes_all_external_ports_and_agrees_with_streaming():
    # For every external input, generate the promised pre-window basis
    # directly. Different incoming path histories need no separate copies.
    for shape in partitions(5):
        R = tuple(shape)
        for S in subshapes(R):
            left = tableaux(S)[0]
            j, b = len(left) + 1, 6 - len(left)
            starts, ends = [], []
            for v in vertices(S, R):
                for y in input_ports(S, v)[0]:
                    starts.append(Boundary(S, R, left, (), 6, v, y))
                for x in output_ports(S, v)[0]:
                    ends.append(Boundary(S, R, left, (), 6, v, x))
            output_index = {out: i for i, out in enumerate(ends)}
            matrix = np.zeros((len(ends), len(starts)), dtype=complex)
            for k, port in enumerate(starts):
                state = decode_input(port)
                if port.row:
                    assert shape_of_word(state.word[:j - 1]) == S
                else:
                    assert state.word[j - 1 if j == 1 else j - 2] == STAR
                assert encode_input(state, j, b) == port
                expected = {state: 1.0}
                for stage in range(j, j + b):
                    expected = evolve(expected, stage)
                actual = {}
                for out, amplitude in scatter(port).items():
                    matrix[output_index[out], k] = amplitude
                    result = decode_output(out)
                    assert encode_output(result, j, b) == out
                    actual[result] = amplitude
                for key in set(actual) | set(expected):
                    assert abs(actual.get(key, 0) - expected.get(key, 0)) < 1e-13
            np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(len(starts)), atol=1e-13)


def test_every_cut_in_a_stream_with_untouched_suffix_and_invalid_flags():
    found = set()
    for word in tableaux((3, 2)):
        for index in range(1, 9):
            states = {initial_state(index, word): 1.0}
            for j in range(1, 7):
                for state in states:
                    expected = {state: 1.0}
                    for b in range(1, 8 - j):
                        expected = evolve(expected, j + b - 1)
                        port = encode_input(state, j, b)
                        assert decode_input(port) == state
                        if port.v is None:
                            found.add("dormant" if port.flag > 1 else "detour")
                        else:
                            found.add("activation" if port.row == STAR else "collision")
                        actual = {decode_output(out): amp for out, amp in scatter(port).items()}
                        for output in set(expected) | set(actual):
                            assert abs(actual.get(output, 0) - expected.get(output, 0)) < 1e-13
                            assert decode_output(encode_output(output, j, b)) == output
                states = evolve(states, j)
    assert found == {"dormant", "detour", "activation", "collision"}
