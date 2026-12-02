"""A bounded exact cancellation filter for a nonabelian symmetric factor.

This does NOT solve general nonabelian factor peeling.  For B=S_m and
U_u|x,y>=|y u^-1,x u>, the simultaneous action on k pair registers becomes
U_u(anchor) tensor W after taking right-relative coordinates.  W swaps the
two (k-1)-tuples of relative permutations and is independent of u.

For m>=2 the anchor's common +1 eigenspace is two-dimensional, spanned
by uniform parity-product fibers; the common -1 space is empty.  Project
onto this common anchor space and measure W's known sign.  A sign correction
on the remaining shared flip removes the B action exactly.  The probability
on a maximally mixed B marginal is 2/(m!)^2, independent of k.  More copies
alone do not improve this FIXED-subset filter's probability.

The larger four-dimensional scalar sector is spanned by the functions
1,sign(x)sign(y),sign(x),sign(y).  Its simultaneous eigenpatterns are
+1,+1,sign(u),-sign(u).  It has fraction 4/(m!)^2, leaving at most an
unknown parity character.  We do not claim this rare filter is an efficient
general quotient channel or a factorial-free S_n algorithm.

The code independently computes intersections of eigenspaces, verifies the
coordinate change on basis states, and checks the scalar/constant filters.
Dense axes and enumerated basis-state counts have separate guards.  Exact
dimension and probability formulas can be evaluated at large m without
constructing group elements.  Numerical eigenspace ranks are not certified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json
from math import factorial, log2, sqrt

import numpy as np
from scipy.linalg import eigh

from gi_pgm_probe import compose, inverse, tensor_product
from gi_product_batch_probe import pair_involution


def _integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def permutation_sign(p):
    return (-1) ** sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))


def _fraction(value):
    return dict(numerator=value.numerator, denominator=value.denominator,
                floating_value=float(value))


def analytic_dimensions(m: int, copies: int) -> dict:
    """No group enumeration; exact integer ranks and rational probabilities."""
    _integer(m, "m")
    _integer(copies, "copies")
    n = factorial(m)
    relative_tuple = n ** (copies - 1)
    const = 1 if m == 1 else 2
    scalar = 1 if m == 1 else 4
    plus = relative_tuple * (relative_tuple + 1) // 2
    minus = relative_tuple * (relative_tuple - 1) // 2
    return dict(m=m, copies=copies, group_order=n, pair_dimension=n * n,
                full_dimension=n ** (2 * copies), relative_tuple_dimension=relative_tuple,
                relative_swap_plus_rank=plus, relative_swap_minus_rank=minus,
                anchor_common_plus_rank=const, anchor_common_minus_rank=0,
                full_common_plus_rank=const * plus, full_common_minus_rank=const * minus,
                constant_union_rank=const * relative_tuple ** 2,
                scalar_union_rank=scalar * relative_tuple ** 2,
                constant_filter_probability=_fraction(Fraction(const, n * n)),
                scalar_filter_probability=_fraction(Fraction(scalar, n * n)),
                constant_filter_log2_probability=log2(const) - 2 * log2(n),
                scalar_filter_log2_probability=log2(scalar) - 2 * log2(n))


def anchor_scalar_basis(m: int, *, max_dimension: int = 1024) -> np.ndarray:
    """Columns have patterns 1,1,sign(u),-sign(u); m=1 has only one column."""
    _integer(m, "m")
    _integer(max_dimension, "max_dimension")
    n = factorial(m)
    if n * n > max_dimension:
        raise ValueError("anchor scalar basis exceeds dimension guard")
    group = tuple(permutations(range(1, m + 1)))
    if m == 1:
        return np.ones((1, 1))
    signs = np.array([permutation_sign(p) for p in group])
    one = np.ones(n * n) / n
    both = np.kron(signs, signs) / n
    first = np.repeat(signs, n) / n
    second = np.tile(signs, n) / n
    return np.column_stack((one, both, (first + second) / sqrt(2), (first - second) / sqrt(2)))


def coordinate_permutation(m: int, copies: int, *, max_states: int = 100_000) -> np.ndarray:
    """Map each old basis index to (anchor x,y; right-relative r tuple,s tuple)."""
    _integer(m, "m")
    _integer(copies, "copies")
    _integer(max_states, "max_states")
    n = factorial(m)
    size = n ** (2 * copies)
    if size > max_states:
        raise ValueError("coordinate enumeration exceeds basis-state guard")
    group = tuple(permutations(range(1, m + 1)))
    lookup = {p: i for i, p in enumerate(group)}
    pairs = tuple(product(group, repeat=2))
    relative_tuple = n ** (copies - 1)
    mapped = []
    for values in product(pairs, repeat=copies):
        x, y = values[0]
        ix, iy = inverse(x), inverse(y)
        relative_x = relative_y = 0
        for xx, yy in values[1:]:
            relative_x = relative_x * n + lookup[compose(xx, ix)]
            relative_y = relative_y * n + lookup[compose(yy, iy)]
        anchor = lookup[x] * n + lookup[y]
        mapped.append(anchor * relative_tuple ** 2 + relative_x * relative_tuple + relative_y)
    return np.array(mapped)


def coordinate_reference(m: int, copies: int, *, max_states: int = 100_000,
                         max_action_checks: int = 2_000_000) -> dict:
    """Exhaustive index checks; supports S3,k2 without dense 1296-square matrices."""
    _integer(max_action_checks, "max_action_checks")
    formulas = analytic_dimensions(m, copies)
    n, size = formulas["group_order"], formulas["full_dimension"]
    if n * size > max_action_checks:
        raise ValueError("coordinate action checks exceed count guard")
    mapped = coordinate_permutation(m, copies, max_states=max_states)
    group = tuple(permutations(range(1, m + 1)))
    lookup = {p: i for i, p in enumerate(group)}
    pairs = tuple(product(group, repeat=2))
    r = formulas["relative_tuple_dimension"]
    mismatches = 0
    for hidden in group:
        hi = inverse(hidden)
        for old_index, values in enumerate(product(pairs, repeat=copies)):
            new_old = 0
            for x, y in values:
                new_old = new_old * n * n + lookup[compose(y, hi)] * n + lookup[compose(x, hidden)]
            anchor, relative = divmod(int(mapped[old_index]), r * r)
            xx, yy = pairs[anchor]
            relative_x, relative_y = divmod(relative, r)
            new_anchor = lookup[compose(yy, hi)] * n + lookup[compose(xx, hidden)]
            expected = new_anchor * r * r + relative_y * r + relative_x
            mismatches += int(mapped[new_old] != expected)
    return dict(m=m, copies=copies, basis_states=size, action_checks=n * size,
                coordinate_bijection=len(set(mapped.tolist())) == size,
                action_mismatches=mismatches, method="basis indices, no dense full-space matrices")


def _intersection(actions, pattern, tolerance):
    # Each I-pattern(u)U_u is positive semidefinite.  Their sum has kernel
    # exactly the intersection of the indicated eigenspaces.
    gram = sum(np.eye(len(u)) - sign * u for u, sign in zip(actions, pattern))
    values, vectors = eigh((gram + gram.T) / 2, check_finite=False, driver="evr")
    cutoff = tolerance * max(1, float(values[-1]))
    if values[0] < -10 * cutoff:
        raise ArithmeticError("intersection constraint sum is not positive")
    zero = values <= cutoff
    return vectors[:, zero] @ vectors[:, zero].T, int(np.count_nonzero(zero))


def analyze(m: int, copies: int, *, max_dimension: int = 1024,
            spectral_tolerance: float = 1e-11) -> dict:
    """Independent dense intersections and the constructive anchor filter."""
    _integer(max_dimension, "max_dimension")
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1e-3")
    formulas = analytic_dimensions(m, copies)
    size, n = formulas["full_dimension"], formulas["group_order"]
    if size > max_dimension:
        raise ValueError("dense nonabelian filter exceeds dimension guard; use coordinate_reference for index-only checks")
    if n * size * size > 8_000_000:
        raise ValueError("dense action cache exceeds matrix entry guard")
    group = tuple(permutations(range(1, m + 1)))
    mapped = coordinate_permutation(m, copies, max_states=max_dimension)
    change = np.zeros((size, size))
    change[mapped, np.arange(size)] = 1
    scalar = anchor_scalar_basis(m, max_dimension=max_dimension)
    const_rank = formulas["anchor_common_plus_rank"]
    const = scalar[:, :const_rank] @ scalar[:, :const_rank].T
    r = formulas["relative_tuple_dimension"]
    swap = np.zeros((r * r, r * r))
    for x, y in product(range(r), repeat=2):
        swap[y * r + x, x * r + y] = 1
    plus, minus = (np.eye(r * r) + swap) / 2, (np.eye(r * r) - swap) / 2
    targets = {"constant_plus": np.kron(const, plus), "constant_minus": np.kron(const, minus)}
    if m >= 2:
        p = np.outer(scalar[:, 2], scalar[:, 2])
        q = np.outer(scalar[:, 3], scalar[:, 3])
        targets["parity_plus"] = np.kron(p, plus) + np.kron(q, minus)
        targets["parity_minus"] = np.kron(p, minus) + np.kron(q, plus)
    local = tuple(pair_involution(m, u) for u in group)
    actions = tuple(tensor_product([u] * copies) for u in local)
    signs = tuple(permutation_sign(u) for u in group)
    patterns = {"constant_plus": (1,) * n, "constant_minus": (-1,) * n}
    if m >= 2:
        patterns.update(parity_plus=signs, parity_minus=tuple(-s for s in signs))
    results = {}
    for name, pattern in patterns.items():
        independent, rank = _intersection(actions, pattern, spectral_tolerance)
        expected = targets[name]
        transformed = change @ independent @ change.T
        error = float(np.linalg.norm(transformed - expected, "fro"))
        eigenrelation = max(float(np.linalg.norm(expected @ np.kron(u, swap) - sign * expected, "fro"))
                            for u, sign in zip(local, pattern))
        results[name] = dict(rank=rank, expected_rank=round(float(np.trace(expected))),
                             projector_error=error, eigenrelation_error=eigenrelation)
    scalar_target = sum(targets.values())
    constant_target = targets["constant_plus"] + targets["constant_minus"]
    return dict(**formulas, coordinate_check=coordinate_reference(m, copies),
                max_action_factorization_error=max(float(np.linalg.norm(change @ a @ change.T - np.kron(u, swap), "fro"))
                                                   for a, u in zip(actions, local)),
                scalar_basis_orthogonality_error=float(np.linalg.norm(scalar.T @ scalar - np.eye(scalar.shape[1]), "fro")),
                intersections=results,
                measured_constant_filter_probability=float(np.trace(constant_target)) / size,
                measured_scalar_filter_probability=float(np.trace(scalar_target)) / size,
                spectral_tolerance=spectral_tolerance,
                warning="A fixed-subset exact filter with factorially small acceptance, not a general efficient nonabelian quotient decoder.")


def filter_channel_reference(m: int, copies: int, *, max_joint_dimension: int = 512) -> dict:
    """Explicit conditional density matrices for the known W-sign correction.

    A two-level child involution X suffices to check the correction algebra.
    The independent coordinate checks connect this factorized model to the
    original simultaneous pair action.  The null input is also checked.
    """
    _integer(max_joint_dimension, "max_joint_dimension")
    formulas = analytic_dimensions(m, copies)
    size = formulas["full_dimension"]
    if 2 * size > max_joint_dimension:
        raise ValueError("joint filter channel exceeds dimension guard")
    basis = anchor_scalar_basis(m, max_dimension=size)
    constant = basis[:, :formulas["anchor_common_plus_rank"]]
    constant = constant @ constant.T
    r = formulas["relative_tuple_dimension"]
    swap = np.zeros((r * r, r * r))
    for x, y in product(range(r), repeat=2):
        swap[y * r + x, x * r + y] = 1
    x_gate = np.array([[0., 1.], [1., 0.]])
    z_gate = np.diag([1., -1.])
    positive_child = (np.eye(2) + x_gate) / 2
    hidden_error = null_error = outcome_error = 0.0
    branches = []
    for sign in (1, -1):
        effect = np.kron(constant, (np.eye(r * r) + sign * swap) / 2)
        expected_probability = float(np.trace(effect)) / size
        if expected_probability < 1e-15:
            continue
        projector = np.kron(np.eye(2), effect)
        for hidden in permutations(range(1, m + 1)):
            action = np.kron(pair_involution(m, hidden), swap)
            joint = (np.eye(2 * size) + np.kron(x_gate, action)) / (2 * size)
            reduced = np.einsum("aibi->ab", (projector @ joint @ projector).reshape(2, size, 2, size))
            probability = float(np.trace(reduced))
            corrected = reduced / probability
            if sign == -1:
                corrected = z_gate @ corrected @ z_gate
            hidden_error = max(hidden_error, float(np.linalg.norm(corrected - positive_child, "fro")))
            outcome_error = max(outcome_error, abs(probability - expected_probability))
        null = np.eye(2 * size) / (2 * size)
        reduced_null = np.einsum("aibi->ab", (projector @ null @ projector).reshape(2, size, 2, size))
        null_error = max(null_error, float(np.linalg.norm(reduced_null / np.trace(reduced_null) - np.eye(2) / 2, "fro")))
        branches.append(dict(relative_swap_sign=sign, probability=expected_probability))
    return dict(m=m, copies=copies, known_phase_branches=branches,
                total_acceptance_probability=sum(b["probability"] for b in branches),
                corrected_hidden_state_error=hidden_error, corrected_null_state_error=null_error,
                outcome_probability_error=outcome_error,
                warning="Conditional exactness is verified, but the filter succeeds with only 2/(m!)^2 for m>=2.")


def _cycle_type(p):
    seen, lengths = set(), []
    for start in range(len(p)):
        if start not in seen:
            length, at = 0, start
            while at not in seen:
                seen.add(at)
                length += 1
                at = p[at] - 1
            lengths.append(length)
    return tuple(sorted(lengths, reverse=True))


def centralizer_reference(m: int, *, max_pair_states: int = 1024) -> dict:
    """Small combinatorial checks of the rejected classical-centralizer shortcut."""
    _integer(m, "m")
    _integer(max_pair_states, "max_pair_states")
    n = factorial(m)
    if n * n > max_pair_states:
        raise ValueError("centralizer pair enumeration exceeds guard")
    group = tuple(permutations(range(1, m + 1)))
    remaining = set(product(group, repeat=2))
    orbit_sizes = []
    orbit_parity_counts = []
    while remaining:
        start = next(iter(remaining))
        orbit, queue = {start}, [start]
        for x, y in queue:
            for u in group:
                nxt = (compose(y, inverse(u)), compose(x, u))
                if nxt not in orbit:
                    orbit.add(nxt)
                    queue.append(nxt)
        remaining -= orbit
        orbit_sizes.append(len(orbit))
        orbit_parity_counts.append(len({permutation_sign(x) * permutation_sign(y) for x, y in orbit}))
    class_sizes = Counter(_cycle_type(p) for p in group)
    collision_count = sum(c * c for c in class_sizes.values())
    preserved_counts = [sum(compose(compose(u, s), inverse(u)) == r
                            for r, s in product(group, repeat=2)) for u in group]
    counterexample = None
    for x, y, u in product(group, repeat=3):
        old = _cycle_type(compose(x, y))
        new = _cycle_type(compose(compose(y, inverse(u)), compose(x, u)))
        if old != new:
            counterexample = dict(x=x, y=y, hidden=u, old_product_type=old, new_product_type=new)
            break
    return dict(m=m, group_order=n, pair_orbit_sizes=sorted(orbit_sizes),
                all_orbits_have_fixed_product_parity=all(c == 1 for c in orbit_parity_counts),
                classes=[dict(cycle_type=shape, size=count, centralizer_order=n // count,
                              within_class_coherence_probability=_fraction(Fraction(1, count)))
                         for shape, count in sorted(class_sizes.items())],
                equal_class_probability=_fraction(Fraction(collision_count, n * n)),
                full_relative_measurement_coherence_probability=_fraction(Fraction(preserved_counts[0], n * n)),
                conditional_equal_class_coherence_probability=_fraction(Fraction(preserved_counts[0], collision_count)),
                preserved_pair_count_independent_of_hidden=len(set(preserved_counts)) == 1,
                single_pair_conjugacy_counterexample=counterexample,
                warning="Only the specified classical-relative measurement is obstructed; coherent cross-copy algorithms are not ruled out.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--copies", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.copies), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
