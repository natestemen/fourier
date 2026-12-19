"""One-grid extraction wiring for the finite layout in slab-free.md §7.

Prices every fixed scan, including inverse control computations. Excludes
the Fourier children, adjacent Young generators, uniform digit rotations
and the two ordinary/compressed region interfaces. See
docs/qft/compiler/extraction-cost.md for the register contract.
"""

from dataclasses import dataclass

if __package__:
    from .exterior_angles import _sum
    from .reversible_gate_ir import BooleanBuilder
    from .slab_crossover import ranked_caps
else:
    from exterior_angles import _sum
    from reversible_gate_ir import BooleanBuilder
    from slab_crossover import ranked_caps


@dataclass(frozen=True)
class ExtractionCost:
    interface: int
    seeds: int
    grouping: int
    chunk: int
    band: int
    unsorts: int

    @property
    def total(self):
        return (self.interface + self.seeds + self.grouping
                + self.chunk + self.band + self.unsorts)


def _width(n, s):
    if type(n) is not int or n < 1:
        raise ValueError("degree must be a positive integer")
    minimum = n.bit_length() + 2
    if s is None:
        return minimum
    if type(s) is not int or s < minimum:
        raise ValueError("insufficient coordinate width")
    return s


def action_cost(n, v, s=None):
    """Upper bound on one extraction's exact Boolean wiring, including rank conversion."""
    s = _width(n, s)
    if type(v) is not int or not 1 <= v <= n:
        raise ValueError("unsupported action capacity")
    return 2000*s*n*v + 5000*s*v*v


def extraction_cost(n, chunks, *, s=None):
    """Charge the two-axis root layout with balanced, nonempty chunks."""
    s = _width(n, s)
    if type(chunks) is not int or not 2 <= chunks <= n:
        raise ValueError("need at least two nonempty chunks per axis")
    w = (n+chunks-1)//chunks
    descriptors = chunks * w.bit_length()
    global_pair = 2 * action_cost(n, n, s)
    return ExtractionCost(
        interface=1000*s*n*n,
        seeds=2*chunks * 10000*s*w*w,
        grouping=2*5000*s*(n*n + descriptors**2) + global_pair,
        chunk=8*chunks * action_cost(n, w, s),
        band=4*chunks * sum(action_cost(n, v, s) for v in ranked_caps(w)),
        unsorts=global_pair,
    )


# Executable inner action wiring for small examples. All arrays and their
# addresses are public. All entries, including the group element, are wires.
def _prefix(builder, flags, s):
    word = builder.const(0, s)
    result = []
    for flag in flags:
        word = _sum(builder, word, (flag,) + builder.const(0, s-1), 0)
        result.append(word)
    return tuple(result)


def _route(circuit, keys, values, output, *, mask=None, swap=False, inverse=False):
    """XOR or swap the records selected by one-based, coherent destination keys."""
    for i, key in enumerate(keys):
        for j in range(len(output)):
            b = BooleanBuilder(circuit)
            hit = b.eq(key, b.const(j+1, len(key)))
            if mask is not None:
                hit = b.band(hit, mask[i])
            src, dst = (values[j], output[i]) if inverse else (values[i], output[j])
            for x, y in zip(src, dst, strict=True):
                if hit == 0 or x == 0:
                    continue
                if hit == 1:
                    if swap:
                        circuit.swap(x, y)
                    else:
                        circuit.xor_into(x, y)
                elif x == 1:
                    circuit.cx(hit, y)
                elif swap:
                    circuit.cx(y, x)
                    circuit.ccx(hit, x, y)
                    circuit.cx(y, x)
                else:
                    circuit.ccx(hit, x, y)
            b.uncompute()


def _identity_tail(circuit, count, permutation):
    for i, word in enumerate(permutation, 1):
        b = BooleanBuilder(circuit)
        inactive = b.ult(count, b.const(i, len(word)))
        for j, wire in enumerate(word):
            if (i >> j) & 1:
                circuit.xor_into(inactive, wire)
        b.uncompute()


def supported_action(circuit, size, permutation, partners, boxes, act):
    """Apply the local rank action, then relabel the local partner array.

    Input is a gathered interval, padded to v. The supplied permutation
    extends by fixed points. A live position is either paired to a
    nonzero partner with blank box, or unpaired with absolute coordinates.
    act(circuit, rank_permutation, packed_boxes) must preserve its control
    and support the action on the live prefix via masked adjacent generators.
    The opposite partner array is relabeled separately.
    """
    v, s = len(permutation), len(size)

    def words(width):
        return tuple(circuit.allocate(width) for _ in range(v))

    flags = BooleanBuilder(circuit)
    active = tuple(flags.band(flags.ule(flags.const(i, s), size),
                              flags.eq(partner, flags.const(0, s)))
                   for i, partner in enumerate(partners, 1))
    moved = words(1)
    _route(circuit, permutation, tuple((f,) for f in active), moved)
    ranks = BooleanBuilder(circuit)
    old = _prefix(ranks, active, s)
    new = _prefix(ranks, tuple(f for f, in moved), s)
    at_destination, action = words(s), words(s)
    _route(circuit, permutation, new, at_destination, inverse=True)
    _route(circuit, old, at_destination, action, mask=active)
    _identity_tail(circuit, old[-1], action)

    packed = words(2*s)
    _route(circuit, old, boxes, packed, mask=active, swap=True)
    act(circuit, action, packed)
    _route(circuit, new, boxes, packed, mask=tuple(f for f, in moved), swap=True)

    # The ranks only depend on the still-unchanged matching and permutation.
    _identity_tail(circuit, old[-1], action)
    _route(circuit, old, at_destination, action, mask=active)
    _route(circuit, permutation, new, at_destination, inverse=True)
    ranks.uncompute()
    _route(circuit, permutation, tuple((f,) for f in active), moved)
    flags.uncompute()
    for array in (packed, at_destination, action, moved):
        for word in array:
            circuit.release(word)

    # Local partner fields follow g, independent of the action on boxes.
    temp = words(s)
    _route(circuit, permutation, partners, temp)
    for original, new_word in zip(partners, temp, strict=True):
        for x, y in zip(original, new_word, strict=True):
            circuit.swap(x, y)
    _route(circuit, permutation, partners, temp, inverse=True)
    for word in temp:
        circuit.release(word)
