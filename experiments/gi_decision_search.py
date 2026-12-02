"""Bounded state-search reductions and a weak-marginal information audit.

The point-stabilizer search below uses an IDEAL membership predicate to
check the classical reduction.  It does not implement the quantum decision
oracle.  For a parent (S_a x S_b)-wreath state, such tests still involve the
unknown S_a factor; embedding their restriction in S_(a+j-1) does not give
an S_b-only decoder.  The resulting cost is poly(b) times the near-full-size
decision cost, not a cheaper local quotient algorithm.

Dense references verify that a correct recovered B parameter can be
untwisted on one fresh parent state, while a wrong guess gives a null A
state.  Null inputs stay null for every guess.  A separate check retains
only the active-coordinate A marginal, whose visibility is 1/|B|.  Any
channel using only these weak marginals needs Omega(|B|^2) copies for a
constant-error quotient conversion; all copies here are supplied states.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import permutations, product
import json
from math import factorial, sqrt

import numpy as np

from gi_pgm_probe import compose, group_elements, inverse, regular_matrix, tensor_product
from gi_product_batch_probe import subgroup_restriction_reference


def _integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _permutation(value, degree, name):
    if (not isinstance(value, tuple)
            or any(not isinstance(x, int) or isinstance(x, bool) for x in value)
            or sorted(value) != list(range(1, degree + 1))):
        raise ValueError(f"{name} must be a permutation of 1,...,{degree}")


def _error(value):
    if isinstance(value, bool):
        raise ValueError("error must lie in [0,1/4)")
    try:
        result = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid error") from exc
    if not 0 <= result < Fraction(1, 4):
        raise ValueError("error must lie in [0,1/4)")
    return result


def _transposition(degree, first, second):
    result = list(range(1, degree + 1))
    result[first - 1], result[second - 1] = result[second - 1], result[first - 1]
    return tuple(result)


def ideal_point_search(degree: int, hidden: tuple[int, ...] | None) -> dict:
    """Recover a permutation using exact left-coset membership, or report null.

    At stage j, H=S_(j-1) fixes j and representatives (k j) index its
    j left cosets.  Membership is checked by composing permutations, not
    by supplying the desired image as an oracle answer.
    """
    _integer(degree, "degree")
    if degree > 10000:
        raise ValueError("point search exceeds degree guard")
    if hidden is not None:
        _permutation(hidden, degree, "hidden")
    current = hidden
    recovered = tuple(range(1, degree + 1))
    stages = []
    for j in range(degree, 1, -1):
        accepted, shifted = [], {}
        for image in range(1, j + 1):
            representative = _transposition(j, image, j)
            candidate = None if current is None else compose(inverse(representative), current)
            if candidate is not None and candidate[-1] == j:
                accepted.append(image)
                shifted[image] = candidate[:-1]
        stages.append(dict(degree=j, tested_cosets=j, accepted_images=accepted))
        if not accepted:
            return dict(degree=degree, recovered=None, stages=stages,
                        membership_tests=sum(s["tested_cosets"] for s in stages))
        if len(accepted) != 1:
            raise ArithmeticError("point-stabilizer cosets did not partition the permutation")
        image = accepted[0]
        representative = _transposition(j, image, j) + tuple(range(j + 1, degree + 1))
        recovered = compose(recovered, representative)
        current = shifted[image]
    return dict(degree=degree, recovered=None if hidden is None else recovered,
                stages=stages, membership_tests=sum(s["tested_cosets"] for s in stages))


def point_search_reference(degree: int, *, max_permutations: int = 10000) -> dict:
    _integer(degree, "degree")
    _integer(max_permutations, "max_permutations")
    if degree > max_permutations:
        raise ValueError("exhaustive point search exceeds permutation guard")
    count = factorial(degree)
    if count > max_permutations:
        raise ValueError("exhaustive point search exceeds permutation guard")
    failures = unique_failures = tests = 0
    for hidden in permutations(range(1, degree + 1)):
        result = ideal_point_search(degree, hidden)
        failures += int(result["recovered"] != hidden)
        unique_failures += sum(len(stage["accepted_images"]) != 1 for stage in result["stages"])
        tests += result["membership_tests"]
    null = ideal_point_search(degree, None)
    return dict(degree=degree, hidden_permutations=count, reconstruction_failures=failures,
                nonunique_hidden_stages=unique_failures, total_ideal_membership_tests=tests,
                null_recovered=null["recovered"], null_membership_tests=null["membership_tests"],
                quantum_cost_scope="Ideal predicate audit only. Actual tests retain the unknown A factor.")


def point_restriction_reference() -> dict:
    """Reuse the independent S3->S2 channel audit and check the null input."""
    record = subgroup_restriction_reference(3, 2)
    source, target = record["source_dimension"], record["target_dimension"]
    spectators = record["coset_pair_dimension"]
    # Every coordinate change leaves the identity invariant, so this is
    # the actual null channel without reconstructing its permutation matrix.
    null = (np.eye(source) / source).reshape(spectators, target, spectators, target)
    reduced = np.einsum("aiaj->ij", null)
    return dict(**record, null_input_error=float(np.linalg.norm(reduced - np.eye(target) / target, "fro")))


def _ordinary_parent(m_a, m_b, s, u):
    """Independent right action in (ordinary A-wreath, ordinary B-pair) order."""
    a_elements = group_elements(m_a)
    b_elements = tuple(permutations(range(1, m_b + 1)))
    a_lookup, b_lookup = {v: i for i, v in enumerate(a_elements)}, {v: i for i, v in enumerate(b_elements)}
    na, nb = len(a_elements), len(b_elements)
    size = na * nb * nb
    operator = np.zeros((size, size))
    si, ui = inverse(s), inverse(u)
    for ai, (x, y, flip) in enumerate(a_elements):
        aa, ab, ba, bb = (si, s, ui, u) if flip else (s, si, u, ui)
        target_a = a_lookup[(compose(x, aa), compose(y, ab), flip ^ 1)]
        for vi, wi in product(range(nb), repeat=2):
            target_v = b_lookup[compose(b_elements[vi], ba)]
            target_w = b_lookup[compose(b_elements[wi], bb)]
            operator[target_a * nb * nb + target_v * nb + target_w,
                     ai * nb * nb + vi * nb + wi] = 1
    return (np.eye(size) + operator) / size


def _guess_action(m_a, m_b, guess):
    """Basis permutation for R(((e_A,guess),e,0))."""
    a_elements = group_elements(m_a)
    group = tuple(permutations(range(1, m_b + 1)))
    lookup, n = {v: i for i, v in enumerate(group)}, len(group)
    gi = inverse(guess)
    mapping = []
    for ai, (_, _, flip) in enumerate(a_elements):
        for x, y in product(group, repeat=2):
            xx, yy = (x, compose(y, gi)) if flip else (compose(x, gi), y)
            mapping.append(ai * n * n + lookup[xx] * n + lookup[yy])
    return np.array(mapping)


def _trace_b(state, a_dimension, b_dimension):
    return np.einsum("aibi->ab", state.reshape(a_dimension, b_dimension, a_dimension, b_dimension))


def known_guess_reference(m_a: int = 2, m_b: int = 2, *, max_dimension: int = 512) -> dict:
    """Correct untwist gives the hidden A child; a wrong guess gives null."""
    for name, value in (("m_a", m_a), ("m_b", m_b), ("max_dimension", max_dimension)):
        _integer(value, name)
    if 2 * m_a ** 2 * m_b ** 2 > max_dimension:
        raise ValueError("known-guess reference exceeds dimension guard")
    na, nb = factorial(m_a), factorial(m_b)
    a_dimension, b_dimension = 2 * na * na, nb * nb
    size = a_dimension * b_dimension
    if size > max_dimension:
        raise ValueError("known-guess reference exceeds dimension guard")
    group_a, group_b = tuple(permutations(range(1, m_a + 1))), tuple(permutations(range(1, m_b + 1)))
    null_a, null_parent = np.eye(a_dimension) / a_dimension, np.eye(size) / size
    correct_error = wrong_error = null_error = 0.0
    correct_cases = wrong_cases = 0
    actions = {guess: _guess_action(m_a, m_b, guess) for guess in group_b}
    for s, u in product(group_a, group_b):
        parent = _ordinary_parent(m_a, m_b, s, u)
        expected = (np.eye(a_dimension) + regular_matrix(m_a, (s, inverse(s), 1))) / a_dimension
        for guess, action in actions.items():
            reduced = _trace_b(parent[np.ix_(action, action)], a_dimension, b_dimension)
            if guess == u:
                correct_cases += 1
                correct_error = max(correct_error, float(np.linalg.norm(reduced - expected, "fro")))
            else:
                wrong_cases += 1
                wrong_error = max(wrong_error, float(np.linalg.norm(reduced - null_a, "fro")))
    for action in actions.values():
        reduced = _trace_b(null_parent[np.ix_(action, action)], a_dimension, b_dimension)
        null_error = max(null_error, float(np.linalg.norm(reduced - null_a, "fro")))
    return dict(m_a=m_a, m_b=m_b, source_dimension=size, target_dimension=a_dimension,
                correct_cases=correct_cases, wrong_cases=wrong_cases,
                correct_guess_error=correct_error, wrong_guess_null_error=wrong_error,
                null_input_error=null_error,
                scope="The hidden B parameter is supplied as a test guess, not learned by this circuit.")


def weak_chi_squared(order_b: int, copies: int) -> Fraction:
    _integer(order_b, "order_b")
    _integer(copies, "copies")
    if copies * (2 * order_b.bit_length() + 1) > 2_000_000:
        raise ValueError("exact weak-state power exceeds integer-bit guard")
    return Fraction(order_b * order_b + 1, order_b * order_b) ** copies - 1


def weak_copy_bound(order_b: int, error=Fraction(0)) -> dict:
    """Exact necessary power inequality plus a conservative rational copy bound.

    Both output states may have trace error delta.  The exact necessary
    inequality is (1+N^-2)^T >= 1+(1-4delta)^2.  Using
    log(1+x)<=x and log z>=2(z-1)/(z+1) yields the rational lower bound
    T >= 2 N^2 (1-4delta)^2 / (2+(1-4delta)^2), without floating logs.
    """
    _integer(order_b, "order_b")
    delta = _error(error)
    gap_squared = (1 - 4 * delta) ** 2
    coarse = 2 * order_b ** 2 * gap_squared / (2 + gap_squared)
    return dict(discarded_factor_order=order_b, trace_distance_error=str(delta),
                necessary_power_base=str(Fraction(order_b ** 2 + 1, order_b ** 2)),
                necessary_power_threshold=str(1 + gap_squared),
                rational_copy_lower_bound=str(coarse),
                integer_copy_lower_bound=(coarse.numerator + coarse.denominator - 1) // coarse.denominator,
                scope="Necessary for channels receiving only weak A marginals; not a lower bound on converters retaining B.")


def weak_marginal_reference(m_a: int = 2, m_b: int = 2, copies: int = 2,
                            *, max_dimension: int = 512) -> dict:
    """Trace actual active B coordinates, then verify the tensor-power moment."""
    for name, value in (("m_a", m_a), ("m_b", m_b), ("copies", copies), ("max_dimension", max_dimension)):
        _integer(value, name)
    if 2 * m_a ** 2 * m_b ** 2 > max_dimension or copies > max_dimension:
        raise ValueError("weak-marginal reference exceeds dimension guard")
    na, nb = factorial(m_a), factorial(m_b)
    a_dimension, b_dimension = 2 * na * na, nb * nb
    source = a_dimension * b_dimension
    target = a_dimension ** copies
    if max(source, target) > max_dimension:
        raise ValueError("weak-marginal reference exceeds dimension guard")
    a_elements = group_elements(m_a)
    # The involutive change swaps the two B coordinates iff the shared flip is1.
    mapping = np.array([ai * b_dimension + (w * nb + v if flip else v * nb + w)
                        for ai, (_, _, flip) in enumerate(a_elements)
                        for v, w in product(range(nb), repeat=2)])
    group_a, group_b = tuple(permutations(range(1, m_a + 1))), tuple(permutations(range(1, m_b + 1)))
    marginal_error = 0.0
    first = None
    for s, u in product(group_a, group_b):
        parent = _ordinary_parent(m_a, m_b, s, u)
        reduced = _trace_b(parent[np.ix_(mapping, mapping)], a_dimension, b_dimension)
        expected = (np.eye(a_dimension) + regular_matrix(m_a, (s, inverse(s), 1)) / nb) / a_dimension
        marginal_error = max(marginal_error, float(np.linalg.norm(reduced - expected, "fro")))
        if first is None:
            first = reduced
    state = tensor_product([first] * copies)
    null = np.eye(target) / target
    chi_squared = target * float(np.sum(state * state.T)) - 1
    exact = weak_chi_squared(nb, copies)
    distance = float(np.sum(np.abs(np.linalg.eigvalsh(state - null))) / 2)
    return dict(m_a=m_a, m_b=m_b, copies=copies, source_dimension=source,
                tensor_dimension=target, visibility=str(Fraction(1, nb)),
                active_marginal_error=marginal_error, chi_squared=chi_squared,
                chi_squared_exact=str(exact), chi_squared_error=abs(chi_squared - float(exact)),
                trace_distance=distance, trace_distance_bound=min(1., sqrt(float(exact)) / 2),
                scope="Only the post-discard weak A marginal is used in this information bound.")


def reference_cases():
    return dict(point_search=[point_search_reference(m) for m in range(2, 6)],
                state_restriction=point_restriction_reference(),
                guessed_untwist=[known_guess_reference(2, 2), known_guess_reference(1, 3)],
                weak_marginals=[weak_marginal_reference(2, 2, t) for t in (1, 2, 3)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(reference_cases(), indent=2, allow_nan=False))
