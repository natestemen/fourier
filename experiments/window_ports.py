"""Exact port and wire reference for a window of streaming induction.

Stage numbers are one-based as in streaming_induction. Within a window
vertex (t,w), t is zero-based and w is an entire skew path from S to R.
The A matrix acts at S + w[:t]. An internal output x advances to the
first x in w[t:] and moves that occurrence to the start of the suffix.
This includes the cases of repeated rows and a changed path at the next
vertex. The last earlier occurrence gives the unique inverse wire.

The expanded partitions, path enumeration and dense arithmetic here are
small-instance references. In a circuit the frozen left/right words are
spectators, except for the last left slot on activation. S and R can be
updated in batches by sorting changed row counts and merging them with
the runs of equal row lengths. The output inverse reconstructs S from R,
the final token and the window slots alone. No copy of the incoming path,
activation time or history of collisions survives the window.
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import NamedTuple

from fourier.compact_shapes import FrobeniusShape
from streaming_induction import (
    STAR, Partition, StreamState, Word, add_row, addable_rows, reference_a,
    removable_rows, remove_row,
)


class Vertex(NamedTuple):
    t: int
    w: Word


def _append(shape: Partition, rows: Word) -> Partition:
    for row in rows:
        shape = add_row(shape, row)
    return shape


def _paths(S: Partition, R: Partition):
    if S == R:
        yield ()
    for x in addable_rows(S):
        if x <= len(R) and (S[x - 1] if x <= len(S) else 0) < R[x - 1]:
            for suffix in _paths(add_row(S, x), R):
                yield (x,) + suffix


def vertices(S: Partition, R: Partition) -> tuple[Vertex, ...]:
    """Enumerate all vertices in time order, for tiny windows only."""
    paths = tuple(_paths(S, R))
    return tuple(Vertex(t, w) for t in range(sum(R) - sum(S) + 1) for w in paths)


def vertex_shape(S: Partition, v: Vertex) -> Partition:
    return _append(S, v.w[:v.t])


def input_ports(S: Partition, v: Vertex) -> tuple[Word, Word]:
    """External (including activation), then internal input rows."""
    rows = removable_rows(vertex_shape(S, v))
    past = set(v.w[:v.t])
    return ((STAR,) + tuple(y for y in rows if y not in past),
            tuple(y for y in rows if y in past))


def output_ports(S: Partition, v: Vertex) -> tuple[Word, Word]:
    """External, then internal output rows."""
    rows = addable_rows(vertex_shape(S, v))
    future = set(v.w[v.t:])
    return (tuple(x for x in rows if x not in future),
            tuple(x for x in rows if x in future))


def wire(v: Vertex, x: int) -> tuple[Vertex, int] | None:
    """Follow token x to the next collision, or exit at this vertex."""
    t, w = v
    if x not in w[t:]:
        return None
    i = w.index(x, t)
    return Vertex(i + 1, w[:t] + (x,) + w[t:i] + w[i + 1:]), x


def unwire(S: Partition, v: Vertex, y: int) -> tuple[Vertex, int] | None:
    """Inverse on a valid input port. The wiring itself is shape-free."""
    t, w = v
    if y not in w[:t]:
        return None
    i = max(j for j in range(t) if w[j] == y)
    return Vertex(i, w[:i] + w[i + 1:t] + (y,) + w[t:]), y


@dataclass(frozen=True)
class Boundary:
    """One port or a deterministic bypass, plus the untouched spectators."""

    S: Partition
    R: Partition
    left: Word
    right: Word
    max_boxes: int
    v: Vertex | None
    row: int
    flag: int = 1
    bypass: Word = ()


def _split(state: StreamState, j: int, b: int) -> tuple[Word, Word, Word]:
    if not (j >= 1 and b >= 1 and j + b - 1 <= len(state.word)):
        raise ValueError("invalid window")
    return state.word[:j - 1], state.word[j - 1:j + b - 1], state.word[j + b - 1:]


def encode_input(state: StreamState, j: int, b: int) -> Boundary:
    """Factor the incoming stream into external inputs or bypass sectors."""
    left, slots, right = _split(state, j, b)
    K = state.prefix.to_partition()
    a = state.token
    if a:
        S, R = add_row(K, a), _append(K, slots)
        if a not in slots:  # The unique S-minus-R box cannot collide.
            return Boundary(S, R, left, right, state.prefix.max_boxes, None, a, 1, slots)
        t = slots.index(a)
        v = Vertex(t, slots[:t] + slots[t + 1:])
    else:
        if j == 1:
            S, t = (), state.flag - 1
        else:
            # The first inactive swap fills the preceding star even if
            # this is the activation stage. The filled slot is now frozen.
            left = left[:-1] + slots[:1]
            S, t = add_row(K, slots[0]), state.flag - 2
        d = slots[1:]
        R = _append(S, d)
        if t >= b:
            return Boundary(S, R, left, right, state.prefix.max_boxes, None, STAR,
                            t - b + 2, d + (STAR,))
        v = Vertex(t, d)
    return Boundary(S, R, left, right, state.prefix.max_boxes, v, a)


def decode_input(port: Boundary) -> StreamState:
    """Reconstruct the input only from the external input label."""
    S, left, a, v = port.S, port.left, port.row, port.v
    if a:
        K = remove_row(S, a)
        slots = port.bypass if v is None else v.w[:v.t] + (a,) + v.w[v.t:]
        flag = 1
    else:
        d = port.bypass[:-1] if v is None else v.w
        t = port.flag + len(d) - 1 if v is None else v.t
        if left:
            K, slots, flag = remove_row(S, left[-1]), left[-1:] + d, t + 2
            left = left[:-1] + (STAR,)
        else:
            K, slots, flag = (), (STAR,) + d, t + 1
    prefix = FrobeniusShape.from_partition(K, max_boxes=port.max_boxes)
    return StreamState(prefix, a, flag, left + slots + port.right)


def encode_output(state: StreamState, j: int, b: int) -> Boundary:
    """Recover an exit port without inspecting the frozen prefix word."""
    left, slots, right = _split(state, j, b)
    R, x = state.prefix.to_partition(), state.token
    S = add_row(R, x) if x else R
    for row in reversed(slots):
        if row:
            S = remove_row(S, row)
    if not x or x not in slots:
        return Boundary(S, R, left, right, state.prefix.max_boxes, None, x, state.flag, slots)
    t = max(i for i, row in enumerate(slots) if row == x)
    v = Vertex(t, slots[:t] + slots[t + 1:])
    return Boundary(S, R, left, right, state.prefix.max_boxes, v, x)


def decode_output(port: Boundary) -> StreamState:
    """Insert the final emission and promote R to the new original prefix."""
    v, x = port.v, port.row
    slots = port.bypass if v is None else v.w[:v.t] + (x,) + v.w[v.t:]
    prefix = FrobeniusShape.from_partition(port.R, max_boxes=port.max_boxes)
    return StreamState(prefix, x, port.flag, port.left + slots + port.right)


def scatter(port: Boundary) -> dict[Boundary, complex]:
    """Reference column through the directed network of local A matrices."""
    if port.v is None:
        return {port: 1.0}
    pending = [defaultdict(complex) for _ in range(len(port.v.w) + 1)]
    pending[port.v.t][port.v, port.row] = 1.0
    result = defaultdict(complex)
    for layer in pending:
        for (v, y), amplitude in layer.items():
            rows, columns, matrix = reference_a(vertex_shape(port.S, v))
            for x, weight in zip(rows, matrix[:, columns.index(y)]):
                dest = wire(v, x)
                if dest is None:
                    result[replace(port, v=v, row=x)] += amplitude * weight
                else:
                    pending[dest[0].t][dest] += amplitude * weight
    return dict(result)


def window_column(state: StreamState, j: int, b: int) -> dict[StreamState, complex]:
    return {decode_output(out): amp for out, amp in scatter(encode_input(state, j, b)).items()}
