"""Deterministically peel an elementary-binary factor from coset states.

Let A=S_m, E=F_2^b, and let the hidden involution in (A x E) wr Z_2
be indexed by (s,t).  The two E coordinates are both translated by t,
independently of the common flip.  Change (u,v) to (u,w=u+v), Hadamard
and measure u, and discard w.  Every syndrome ell is uniform and leaves
the A wr Z_2 register in the signed coset state
rho_s^eps=(I+eps R(h_s))/|A wr Z_2|, eps=(-1)^(ell dot t).

For any nonidentity involution h in any finite group G, the channel
(g1,g2)->(g1,g2 g1^-1), followed by tracing the relative register, maps
rho_h^eps1 tensor rho_h^eps2 to rho_h^(eps1 eps2).  This remains true
for real visibilities eps_i in [-1,1].  The identity term and simultaneous
right action survive the trace; the two single-register right actions do
not have a fixed relative coordinate and vanish.

Among b+1 syndromes there is always a nonempty zero-XOR subset.  Select
one by binary elimination and fuse the corresponding signed states.  The
output is an ordinary positive A coset state with probability ONE.  Under
the null hypothesis every conditional child state is maximally mixed, and
fusion preserves that state.  The selected subset depends on the measured
syndromes, but every conditional branch has the same output, under either
hypothesis.  Fresh disjoint blocks therefore produce independent outputs.

All measurement outcomes are accepted: no postselection or inverse
factorial probability appears.  The procedure uses b+1 input coset states,
O(b) Clifford gates per input for the binary instrument, polynomial binary
elimination, and at most b reversible group-coordinate fusions.  Measurement
can be deferred by retaining records, and discarded registers can remain as
an environment.  This is a channel with a polynomial Stinespring dilation,
NOT a clean image reflection or an environment-resetting unitary decoder.

The dense code below checks the channel, not its finite-gate compilation.
It does not peel a general nonabelian factor and does not solve balanced
S_a x S_b composition or remove the factorial bound for S_n.

Literature context: Imran and Ivanyos, "Zero sum subsequences and hidden
subgroups", Quantum Information Processing 23, 14 (2024), Lemma 2,
https://doi.org/10.1007/s11128-023-04228-2 (preprint arXiv:2304.08376).
Their central elementary-abelian subgroup conversion uses zero-sum
syndromes.  Here the diagonal E is central even when A is nonabelian, and
the quotient is (A wr Z_2) x E; the last E is a spectator.  This module
provides an explicit verified specialization, not a novelty claim or an
extension of their full nilpotent-HSP algorithm to arbitrary A.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import permutations, product
import json
from math import factorial, sqrt

import numpy as np

from gi_pgm_probe import (compose, group_elements, group_inverse, inverse,
                          multiply, regular_matrix)


def _integer(value, name, minimum=0):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _permutation(m, s):
    if (not isinstance(s, tuple) or any(not isinstance(x, int) or isinstance(x, bool) for x in s)
            or sorted(s) != list(range(1, m + 1))):
        raise ValueError("s must be a permutation of 1,...,m")


def signed_coset_state(m: int, s: tuple[int, ...], visibility: float = 1.0,
                       *, max_group_dimension: int = 128) -> np.ndarray:
    _integer(m, "m", 1)
    _integer(max_group_dimension, "max_group_dimension", 1)
    _permutation(m, s)
    if not np.isfinite(visibility) or not -1 <= visibility <= 1:
        raise ValueError("visibility must be in [-1,1]")
    g = 2 * factorial(m) ** 2
    if g > max_group_dimension:
        raise ValueError("signed coset state exceeds group dimension guard")
    return (np.eye(g) + visibility * regular_matrix(m, (s, inverse(s), 1))) / g


@lru_cache(maxsize=8)
def _fusion_indices(m):
    elements = group_elements(m)
    lookup = {g: i for i, g in enumerate(elements)}
    return np.array([[lookup[multiply(y, x)] for x in elements] for y in elements])


def _fusion_multiplier(m, second):
    indices = _fusion_indices(m)
    return np.sum(second[indices[:, :, None], indices[:, None, :]], axis=0)


def fuse_signed_states(m: int, first: np.ndarray, second: np.ndarray,
                       *, max_group_dimension: int = 128) -> np.ndarray:
    """Exact partial trace using indices, without forming a |G|^2-square unitary.

    This implements a channel on arbitrary two input density matrices; it
    does not assume the input states are signed coset states.
    """
    _integer(m, "m", 1)
    _integer(max_group_dimension, "max_group_dimension", 1)
    g = 2 * factorial(m) ** 2
    if g > max_group_dimension:
        raise ValueError("fusion group dimension exceeds guard")
    if first.shape != (g, g) or second.shape != (g, g):
        raise ValueError("input states have incorrect dimensions")
    return first * _fusion_multiplier(m, second)


def dense_fusion_reference(m: int, first: np.ndarray, second: np.ndarray,
                           *, max_joint_dimension: int = 512) -> np.ndarray:
    """Independent permutation-unitary construction followed by a partial trace."""
    _integer(m, "m", 1)
    _integer(max_joint_dimension, "max_joint_dimension", 1)
    g = 2 * factorial(m) ** 2
    if g * g > max_joint_dimension:
        raise ValueError("dense joint fusion dimension exceeds guard")
    elements = group_elements(m)
    if first.shape != (g, g) or second.shape != (g, g):
        raise ValueError("input states have incorrect dimensions")
    lookup = {x: i for i, x in enumerate(elements)}
    unitary = np.zeros((g * g, g * g))
    for i, j in product(range(g), repeat=2):
        relative = multiply(elements[j], group_inverse(elements[i]))
        unitary[i * g + lookup[relative], i * g + j] = 1
    transformed = unitary @ np.kron(first, second) @ unitary.T
    return np.einsum("aibi->ab", transformed.reshape(g, g, g, g))


def zero_xor_subset(syndromes: tuple[int, ...], bits: int) -> tuple[int, ...] | None:
    """Find a nonempty dependent subset, not an empty 'solution'."""
    _integer(bits, "bits")
    for syndrome in syndromes:
        _integer(syndrome, "syndrome")
        if syndrome >= 1 << bits:
            raise ValueError("syndrome exceeds declared width")
    pivots = {}
    for i, syndrome in enumerate(syndromes):
        word, combination = syndrome, 1 << i
        for bit in range(bits):
            if not ((word >> bit) & 1):
                continue
            if bit in pivots:
                word ^= pivots[bit][0]
                combination ^= pivots[bit][1]
            else:
                pivots[bit] = (word, combination)
                break
        if word == 0:
            return tuple(j for j in range(len(syndromes)) if (combination >> j) & 1)
    return None


def binary_pair_transform(bits: int) -> np.ndarray:
    """Rows (ell,w), columns (u,v): w=u+v, followed by Hadamards on u."""
    _integer(bits, "bits")
    h = 1 << bits
    if h * h > 1024:
        raise ValueError("binary pair transform exceeds dimension guard")
    matrix = np.zeros((h * h, h * h))
    for u, v, ell in product(range(h), repeat=3):
        matrix[ell * h + (u ^ v), u * h + v] = (-1) ** ((ell & u).bit_count() % 2) / sqrt(h)
    return matrix


def _joint_hidden_state(m, bits, s, t):
    """Independent wreath-product right action in (A-pair,flip,E-pair) order."""
    elements = group_elements(m)
    lookup = {g: i for i, g in enumerate(elements)}
    h, g = 1 << bits, len(elements)
    size = g * h * h
    operator = np.zeros((size, size))
    si = inverse(s)
    for a_index, (a, b, c) in enumerate(elements):
        aa, bb = (compose(a, si), compose(b, s)) if c else (compose(a, s), compose(b, si))
        target_a = lookup[(aa, bb, c ^ 1)]
        for u, v in product(range(h), repeat=2):
            column = a_index * h * h + u * h + v
            row = target_a * h * h + (u ^ t) * h + (v ^ t)
            operator[row, column] = 1
    return (np.eye(size) + operator) / size


def binary_child_instrument(m: int, bits: int, s: tuple[int, ...], t: int,
                            *, null: bool = False, max_dimension: int = 1200) -> tuple:
    """Return actual outcome probabilities and conditional child states.

    The E translation t is used only to build the test input, never to
    choose the transform, measured syndrome, or later dependent subset.
    """
    _integer(m, "m", 1)
    _integer(bits, "bits")
    _integer(t, "t")
    _integer(max_dimension, "max_dimension", 1)
    _permutation(m, s)
    h, g = 1 << bits, 2 * factorial(m) ** 2
    if t >= h:
        raise ValueError("hidden binary element exceeds declared width")
    size = g * h * h
    if size > max_dimension:
        raise ValueError("joint binary instrument exceeds dimension guard")
    state = np.eye(size) / size if null else _joint_hidden_state(m, bits, s, t)
    transform = binary_pair_transform(bits)
    arranged = state.reshape(g, h * h, g, h * h)
    result = []
    for ell in range(h):
        kraus_rows = transform[ell * h:(ell + 1) * h]
        unnormalized = np.einsum("ki,aibj,kj->ab", kraus_rows, arranged, kraus_rows, optimize=True)
        probability = float(np.trace(unnormalized))
        result.append((probability, unnormalized / probability))
    return tuple(result)


def analyze(m: int, bits: int, *, max_dimension: int = 1200,
            max_conditional_branches: int = 4096) -> dict:
    """Exhaustively audit conditional branches, including outcome-dependent selection."""
    _integer(m, "m", 1)
    _integer(bits, "bits")
    _integer(max_dimension, "max_dimension", 1)
    _integer(max_conditional_branches, "max_conditional_branches", 1)
    h, g, inputs = 1 << bits, 2 * factorial(m) ** 2, bits + 1
    if g > 128 or g * h * h > max_dimension:
        raise ValueError("joint binary instrument or fusion group exceeds dimension guard")
    branches = factorial(m) * h * h ** inputs
    if branches > max_conditional_branches:
        raise ValueError("complete conditional enumeration exceeds count guard")
    group = tuple(permutations(range(1, m + 1)))
    transform = binary_pair_transform(bits)
    null_outcomes = binary_child_instrument(m, bits, group[0], 0, null=True, max_dimension=max_dimension)
    mixed = np.eye(g) / g
    uniform_error = null_error = conditional_error = output_error = null_output_error = 0.0
    null_multipliers = tuple(_fusion_multiplier(m, state) for _, state in null_outcomes)
    max_selected = 0
    subset_sizes = set()
    for s, t in product(group, range(h)):
        outcomes = binary_child_instrument(m, bits, s, t, max_dimension=max_dimension)
        multipliers = tuple(_fusion_multiplier(m, state) for _, state in outcomes)
        expected = signed_coset_state(m, s)
        for ell, (probability, state) in enumerate(outcomes):
            sign = (-1) ** ((ell & t).bit_count() % 2)
            conditional_error = max(conditional_error, float(np.linalg.norm(state - signed_coset_state(m, s, sign), "fro")))
            uniform_error = max(uniform_error, abs(probability - 1 / h), abs(null_outcomes[ell][0] - 1 / h))
            null_error = max(null_error, float(np.linalg.norm(null_outcomes[ell][1] - mixed, "fro")))
        for syndromes in product(range(h), repeat=inputs):
            subset = zero_xor_subset(syndromes, bits)
            if not subset:
                raise ArithmeticError("b+1 syndromes had no nonempty linear dependence")
            max_selected = max(max_selected, len(subset))
            subset_sizes.add(len(subset))
            output = outcomes[syndromes[subset[0]]][1]
            null_output = null_outcomes[syndromes[subset[0]]][1]
            for index in subset[1:]:
                output = output * multipliers[syndromes[index]]
                null_output = null_output * null_multipliers[syndromes[index]]
            output_error = max(output_error, float(np.linalg.norm(output - expected, "fro")))
            null_output_error = max(null_output_error, float(np.linalg.norm(null_output - mixed, "fro")))
    return dict(m=m, binary_bits=bits, binary_group_order=h, child_group_order=g,
                source_group_order=g * h * h, input_states_per_output=inputs,
                hidden_parameter_pairs=len(group) * h, syndrome_sequences=h ** inputs,
                checked_conditional_branches=branches, accepted_outcome_probability=1.0,
                possible_selected_subset_sizes=sorted(subset_sizes), max_fusions=max_selected - 1,
                binary_transform_orthogonality_error=float(np.linalg.norm(transform @ transform.T - np.eye(h * h), "fro")),
                uniform_outcome_probability_error=uniform_error,
                conditional_signed_state_error=conditional_error,
                conditional_null_state_error=null_error,
                all_hidden_output_branches_error=output_error,
                all_null_output_branches_error=null_output_error,
                disjoint_block_independence_reason="Every conditional output is the same child state; fresh input blocks and independent processing give product outputs.",
                retained_environment_warning="A Stinespring implementation retains syndrome, unused-input, and fusion-relative records; it is not a clean reflection.",
                warning="Exact-channel algebra checked densely; no general nonabelian-factor decoder or factorial-free S_n algorithm is established.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--bits", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.bits), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
