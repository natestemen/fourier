"""Bounded classical audits of two specific quotient-converter interfaces.

For fixed nonnegative subset weights summing to one, the raw cancellation
stack has Gram matrix F_w=sum_J w_J Pi_J and Tr(F_w)/D=1/M, where
M=(m!)^2/2.  Changing the weights cannot improve its average success on
the actual maximally mixed B marginal.  A bounded odd degree-d singular
value polynomial satisfies |p(s)| <= pi*d*s/2, hence its average success
is at most pi^2*d^2/(4*M).  The numerical response checked here is the
ordinary Grover/Chebyshev polynomial sin(d*arcsin(c*s)), 0<c<=1.
This is a restriction on this raw-stack access interface, NOT a lower
bound on all converters, all adaptive measurements, or all HSP algorithms.

Separately, an exact signed-projector decision oracle has linear Walsh
coefficient K_1=U/2.  Measuring its Walsh label instead produces the effect
K_1^dagger K_1=I/4, which loses the sign correlation for a traceless U.
The pair-only U_u is not traceless (Tr U_u=m!), so both conventions are
reported explicitly.  No efficient implementation or novelty is claimed.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import product
import json
from math import factorial, isqrt, pi, prod

import numpy as np
from scipy.linalg import eigh

from gi_pgm_probe import hidden_involutions, regular_matrix
from gi_polar_quotient import FourierProjectors, _full_terms, _subsets
from gi_product_batch_probe import pair_blocks, pair_involution


def _integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _weights(copies, weights):
    subsets = _subsets(copies)
    if weights is None:
        value = np.full(len(subsets), 1 / len(subsets))
    else:
        value = np.asarray(weights, dtype=float)
        if value.shape != (len(subsets),):
            raise ValueError("weights must have one entry per nonempty subset")
        if np.any(~np.isfinite(value)) or np.any(value < 0) or abs(float(np.sum(value)) - 1) > 1e-12:
            raise ValueError("weights must be finite, nonnegative, and sum to one")
        value = value / np.sum(value)  # only remove floating-point sum drift
    return subsets, dict(zip(subsets, value)), value


def _parameters(m, copies, max_dimension, degrees, dilution, max_subsets):
    for name, value, minimum in (("m", m, 2), ("copies", copies, 1),
                                 ("max_dimension", max_dimension, 1), ("max_subsets", max_subsets, 1)):
        _integer(value, name, minimum)
    # Reject before constructing permutations, irreps, or 2**copies-sized lists.
    if copies > max_subsets.bit_length() or (1 << copies) - 1 > max_subsets:
        raise ValueError("subset enumeration exceeds count guard")
    if m > 5:
        raise ValueError("local permutation enumeration exceeds guard")
    degrees = tuple(degrees)
    if not degrees:
        raise ValueError("at least one degree is required")
    for degree in degrees:
        _integer(degree, "degree")
        if degree % 2 == 0 or degree > 100001:
            raise ValueError("degrees must be odd and <=100001")
    if not np.isfinite(dilution) or not 0 < dilution <= 1:
        raise ValueError("dilution must lie in (0,1]")
    return degrees


def degree_lower_bound(mass: int, delta=Fraction(1, 10)) -> dict:
    """Necessary degree, with exact integers even when mass exceeds float range.

    Visibility <= accepted probability implies p_good >= 1-2*delta.
    Thus d^2 >= 4*M*(1-2*delta)/pi^2.  Using pi<22/7 gives the strictly
    weaker rational inequality d^2 > 49*M*(1-2*delta)/121.  The returned
    integer bound uses only that rigorous inequality; it is not a rounded
    floating-point evaluation of pi.  It is necessary, not sufficient.
    """
    _integer(mass, "mass")
    if isinstance(delta, bool):
        raise ValueError("delta must lie in [0,1/2)")
    try:
        error = Fraction(str(delta)) if isinstance(delta, float) else Fraction(delta)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("delta must lie in [0,1/2)") from exc
    if not 0 <= error < Fraction(1, 2):
        raise ValueError("delta must lie in [0,1/2)")
    rational = Fraction(49 * mass, 121) * (1 - 2 * error)
    lower = isqrt(rational.numerator // rational.denominator) + 1
    odd_lower = lower if lower % 2 else lower + 1
    return dict(mass=mass, trace_error=str(error), required_visibility=str(1 - 2 * error),
                squared_degree_strict_lower_bound=str(rational),
                integer_degree_lower_bound=lower, odd_degree_lower_bound=odd_lower,
                exact_relation="d^2 >= 4*M*(1-2*delta)/pi^2 > 49*M*(1-2*delta)/121",
                scope="Necessary only for bounded odd-polynomial amplification of this normalized cancellation stack.")


def _metrics(size, terms, weights, action, hidden_count, degrees, dilution):
    frame = np.zeros((size, size))
    for registers, _, basis in terms:
        frame += weights[registers] * (basis @ basis.T)
    values, vectors = eigh((frame + frame.T) / 2, check_finite=False)
    if values[0] < -1e-9 or values[-1] > 1 + 1e-9:
        raise ArithmeticError("invalid weighted frame spectrum")
    values = np.clip(values, 0, 1)
    result = dict(dimension=size, raw_trace=float(np.trace(frame)),
                  second_trace=float(np.sum(frame * frame.T)), methods=[])
    for degree in degrees:
        amplitude = np.sin(degree * np.arcsin(dilution * np.sqrt(values)))
        # p(sqrt(lambda))/sqrt(lambda) has the continuous value d*c at zero.
        diagonal = np.full(size, degree * dilution, dtype=float)
        np.divide(amplitude, np.sqrt(values), out=diagonal, where=values > 0)
        filter_matrix = (vectors * diagonal) @ vectors.T
        effects = np.zeros_like(frame)
        visibility = np.zeros(hidden_count)
        for registers, sign, basis in terms:
            changed = filter_matrix @ basis
            weight = weights[registers]
            effects += weight * (changed @ changed.T)
            for hidden in range(hidden_count):
                visibility[hidden] += sign * weight * np.sum(changed * action(registers, hidden, changed))
        expected = (vectors * amplitude ** 2) @ vectors.T
        result["methods"].append(dict(degree=degree, success_trace=float(np.sum(amplitude ** 2)),
                                      visibility_trace=visibility,
                                      effect_sum_error=float(np.linalg.norm(effects - expected, "fro")),
                                      pointwise_bound_violation=float(np.max(amplitude ** 2 - pi ** 2 * degree ** 2 * values / 4))))
    return result


def _aggregate(m, copies, blocks, weights, degrees, dilution, method):
    dimension = factorial(m) ** (2 * copies)
    mass = factorial(m) ** 2 // 2
    raw, second, coverage, count = 0., 0., 0, 0
    totals = [dict(success=0., visibility=np.zeros(factorial(m)), effect_error=0., pointwise_error=0.) for _ in degrees]
    for multiplicity, block in blocks:
        count += 1
        coverage += multiplicity * block["dimension"]
        raw += multiplicity * block["raw_trace"]
        second += multiplicity * block["second_trace"]
        for target, value in zip(totals, block["methods"]):
            target["success"] += multiplicity * value["success_trace"]
            target["visibility"] += multiplicity * value["visibility_trace"]
            target["effect_error"] = max(target["effect_error"], value["effect_sum_error"])
            target["pointwise_error"] = max(target["pointwise_error"], value["pointwise_bound_violation"])
    if coverage != dimension:
        raise ArithmeticError("incomplete Fourier coverage")
    norm2 = float(np.sum(weights ** 2))
    expected_second = norm2 / mass + (1 - norm2) / mass ** 2
    outputs = []
    for degree, total in zip(degrees, totals):
        visibility = total["visibility"] / dimension
        success = total["success"] / dimension
        bound = min(1., pi ** 2 * degree ** 2 / (4 * mass))
        outputs.append(dict(degree=degree, good_probability=success, success_upper_bound=bound,
                            visibility_by_hidden=visibility.tolist(), trace_error_by_hidden=((1 - visibility) / 2).tolist(),
                            visibility_success_bound_violation=float(max(0., np.max(np.abs(visibility)) - success)),
                            success_bound_violation=max(0., success - bound),
                            effect_sum_error=total["effect_error"], pointwise_bound_violation=total["pointwise_error"]))
    return dict(m=m, copies=copies, method=method, mass=mass, ambient_dimension=dimension,
                complete_coverage=True, blocks=count, weights=weights.tolist(), dilution=dilution,
                raw_good_probability=raw / dimension, raw_good_probability_formula=1 / mass,
                raw_trace_error=abs(raw / dimension - 1 / mass),
                second_moment=second / dimension, second_moment_formula=expected_second,
                second_moment_error=abs(second / dimension - expected_second), amplified=outputs,
                warning="Floating-point bounded-instance audit, not a universal converter lower bound or efficient circuit compiler.")


def analyze(m: int, copies: int, weights=None, *, degrees=(1, 3, 7), dilution=1.,
            max_dimension=1600, max_label_tuples=4096, max_subsets=255) -> dict:
    """Complete ordered Fourier tuples; arbitrary weights need not be symmetric."""
    degrees = _parameters(m, copies, max_dimension, degrees, dilution, max_subsets)
    _integer(max_label_tuples, "max_label_tuples")
    _, weight_map, weight_array = _weights(copies, weights)
    local = pair_blocks(m)
    if len(local) ** copies > max_label_tuples or max(b.degree for b in local) ** copies > max_dimension:
        raise ValueError("complete Fourier enumeration exceeds guard; no sectors dropped")
    factory = FourierProjectors(m, max_dimension, 1e-10)
    def blocks():
        for labels in product(range(len(local)), repeat=copies):
            size = prod(local[i].degree for i in labels)
            multiplicity = prod(local[i].multiplicity for i in labels)
            action = lambda registers, hidden, matrix: factory.action(labels, registers, hidden, matrix)
            yield multiplicity, _metrics(size, factory.terms(labels), weight_map, action, factorial(m), degrees, dilution)
    return _aggregate(m, copies, blocks(), weight_array, degrees, dilution, "ordered_fourier")


def dense_reference(m: int, copies: int, weights=None, *, degrees=(1, 3, 7), dilution=1.,
                    max_dimension=1600, max_subsets=255) -> dict:
    """Independent anchor/relative-coordinate projectors on the full pair space."""
    degrees = _parameters(m, copies, max_dimension, degrees, dilution, max_subsets)
    order, local_size = factorial(m), factorial(m) ** 2
    size = local_size ** copies
    if size > max_dimension:
        raise ValueError("dense pair-space reference exceeds dimension guard")
    _, weight_map, weight_array = _weights(copies, weights)
    actions = tuple(np.argmax(pair_involution(m, h[0]), axis=0) for h in hidden_involutions(m))
    indices = np.array(np.unravel_index(np.arange(size), (local_size,) * copies))
    cache = {}
    def action(registers, hidden, matrix):
        key = (registers, hidden)
        if key not in cache:
            changed = indices.copy()
            for register in registers:
                changed[register] = actions[hidden][changed[register]]
            cache[key] = np.ravel_multi_index(changed, (local_size,) * copies)
        return matrix[cache[key]]
    block = _metrics(size, _full_terms(m, copies), weight_map, action, order, degrees, dilution)
    return _aggregate(m, copies, [(1, block)], weight_array, degrees, dilution, "dense_coordinates")


def signed_walsh_reference(m: int = 2, *, max_dimension=128) -> dict:
    """Exact signed effect oracle, coherent Walsh label, and actual child output.

    The witness is already present when the oracle is given the hidden u;
    it refutes a coefficient-squaring inference, not a decision-to-conversion
    theorem with a stronger interference or oracle interface.
    """
    _integer(m, "m", 2)
    _integer(max_dimension, "max_dimension")
    if m > 5 or 2 * factorial(m) ** 2 > max_dimension:
        raise ValueError("signed Walsh reference exceeds dimension guard")
    results = []
    flip = np.array([[0., 1.], [1., 0.]])
    for h in hidden_involutions(m):
        unitary = regular_matrix(m, h)
        size = unitary.shape[0]
        identity = np.eye(size)
        plus, minus = (identity + unitary) / 2, (identity - unitary) / 2
        # Prepare a uniform sign, query its accepting projector, apply H.
        linear_zero, linear_one = (plus + minus) / 2, (plus - minus) / 2
        effect = linear_one.T @ linear_one
        hadamard = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
        success_stack = np.concatenate((plus, minus), axis=0) / np.sqrt(2)
        walsh_stack = np.kron(hadamard, identity) @ success_stack
        parent = (np.eye(2 * size) + np.kron(flip, unitary)) / (2 * size)
        child = np.einsum("abij,ji->ab", parent.reshape(2, size, 2, size).transpose(0, 2, 1, 3), effect)
        probability = float(np.trace(child))
        child /= probability
        target = (np.eye(2) + flip) / 2
        pair = pair_involution(m, h[0])
        pair_effect = (pair / 2).T @ (pair / 2)
        pair_size = pair.shape[0]
        pair_parent = (np.eye(2 * pair_size) + np.kron(flip, pair)) / (2 * pair_size)
        pair_child = np.einsum("abij,ji->ab", pair_parent.reshape(2, pair_size, 2, pair_size).transpose(0, 2, 1, 3), pair_effect)
        pair_probability = float(np.trace(pair_child))
        pair_child /= pair_probability
        # Pair U has trace N: signed B operators are not normalized states,
        # and measuring A's eigenvalue does not give uniform +/- outcomes.
        pair_trace_fraction = float(np.trace(pair) / pair_size)
        results.append(dict(hidden=list(h[0]), oracle_projector_error=float(np.linalg.norm(plus @ plus - plus, "fro")),
                            linear_identity_error=float(np.linalg.norm(linear_zero + linear_one @ unitary - identity, "fro")),
                            coherent_walsh_stack_error=float(np.linalg.norm(walsh_stack - np.concatenate((linear_zero, linear_one), axis=0), "fro")),
                            linear_correlation=float(np.trace(linear_one @ unitary) / size),
                            squared_coefficient_error=float(np.linalg.norm(effect - identity / 4, "fro")),
                            branch_probability=probability,
                            squared_coefficient_correlation=float(np.trace(effect @ unitary) / size),
                            child_null_error=float(np.linalg.norm(child - np.eye(2) / 2, "fro")),
                            child_trace_error=float(np.sum(np.abs(np.linalg.eigvalsh(child - target))) / 2),
                            pair_only_trace=float(np.trace(pair)),
                            pair_only_conditional_visibility=float(np.trace(pair_effect @ pair) / np.trace(pair_effect)),
                            pair_child_probability=pair_probability,
                            pair_child_visibility=float(np.trace(pair_child @ flip)),
                            pair_child_formula_error=float(np.linalg.norm(pair_child - (np.eye(2) + pair_trace_fraction * flip) / 2, "fro")),
                            pair_signed_operator_traces=[1 + pair_trace_fraction, 1 - pair_trace_fraction],
                            pair_sign_probabilities=[(1 + pair_trace_fraction) / 2, (1 - pair_trace_fraction) / 2]))
    return dict(m=m, results=results, warning="Known-u signed-oracle counterexample; wreath U is traceless, pair-only U is not.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m", type=int)
    parser.add_argument("copies", type=int)
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    method = dense_reference if args.dense else analyze
    print(json.dumps(method(args.m, args.copies, args.weights), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
