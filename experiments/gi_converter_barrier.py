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

from gi_pgm_probe import hidden_involutions, regular_matrix, tensor_product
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


def _fuse_qubit_density(state, copies, registers):
    """Explicit XOR-relative-coordinate unitary, followed by partial trace.

    Z2 is a sufficient test A: its nonidentity regular involution is X.
    Keeping one selected coordinate and XORing it into the other selected
    coordinates implements the general group-coordinate fusion in this case.
    """
    anchor = registers[0]
    others = tuple(i for i in range(copies) if i != anchor)
    mapped = []
    for bits in product((0, 1), repeat=copies):
        output = (bits[anchor],) + tuple(bits[i] ^ bits[anchor] if i in registers else bits[i] for i in others)
        mapped.append(sum(bit << (copies - i - 1) for i, bit in enumerate(output)))
    inverse = np.argsort(mapped)
    changed = state[np.ix_(inverse, inverse)].reshape(2, 2 ** (copies - 1), 2, 2 ** (copies - 1))
    return np.trace(changed, axis1=1, axis2=3)


def _parity_effects(m, copies, instrument, known_local):
    """Complete candidate-independent POVMs, all labels having nonempty J."""
    size = factorial(m) ** (2 * copies)
    identity = np.eye(size)
    if instrument == "known_candidate":
        # The fixed known candidate is the identity permutation, not hidden u.
        registers = tuple(range(copies))
        action = tensor_product(known_local for _ in registers)
        return [(registers, sign, (identity + sign * action) / 2) for sign in (1, -1)]
    if instrument == "basis_adaptive":
        # A computational-basis measurement chooses BOTH J and z from B.
        # This deliberately breaks register-permutation symmetry.
        assignments = {}
        local_size = factorial(m) ** 2
        for index, digits in enumerate(product(range(local_size), repeat=copies)):
            registers = tuple(i for i, digit in enumerate(digits) if digit % 2)
            if not registers:
                registers = (0,)
            sign = 1 if sum((i + 1) * digit for i, digit in enumerate(digits)) % 3 else -1
            assignments.setdefault((registers, sign), []).append(index)
        effects = []
        for (registers, sign), indices in sorted(assignments.items()):
            diagonal = np.zeros(size)
            diagonal[indices] = 1
            effects.append((registers, sign, np.diag(diagonal)))
        return effects
    if instrument == "weighted_cancellation":
        subsets = _subsets(copies)
        raw_weights = np.arange(1, len(subsets) + 1, dtype=float)
        weights = dict(zip(subsets, raw_weights / np.sum(raw_weights)))
        effects = [(registers, sign, weights[registers] * (basis @ basis.T))
                   for registers, sign, basis in _full_terms(m, copies)]
        # F_w<=I because it is a convex sum of projectors.  Split the
        # failure effect into an unbiased sign on a fixed NONEMPTY subset.
        failure = identity - sum(effect for _, _, effect in effects)
        effects.extend([((0,), sign, failure / 2) for sign in (1, -1)])
        return effects
    raise ValueError("unknown parity-game instrument")


def parity_game_reference(m: int, copies: int, instrument="known_candidate", *, max_dimension=1600) -> dict:
    """Exact parity-prediction interface, checked with biased sign priors.

    For any traceless A involution R and pair involution U_u, the parent
    (I+R tensor U_u)/(d_A*N^2) is a classical mixture of A-sign states
    (I+epsilon*R)/d_A and normalized B states
    sigma_u^epsilon=(I+epsilon*U_u)/(N^2+epsilon*N), with prior
    (1+epsilon/N)/2.  The identity prior*sigma=(I+epsilon*U_u)/(2*N^2)
    gives E[z prod_(i in J) epsilon_i]=sum_(J,z)z Tr(E_(J,z)U_u^J)/D.
    After selected fusion and known sign correction, the child trace error
    is exactly the game mistake probability, even when J depends on B.
    Under null the signs are fair and independent of B, so output is null.

    This bounded reference checks the game by normalized density matrices,
    independently contracts the full parent expansion into actual A density
    matrices, and implements fusion by an explicit basis permutation.  It
    uses the abstract child group A=Z2, not a purported efficient general
    measurement.  All three sample POVMs are complete and positive by their
    projector/convex-complement constructions.  No branch is postselected.
    """
    _integer(m, "m", 2)
    _integer(copies, "copies")
    _integer(max_dimension, "max_dimension")
    if m > 5 or copies > 2:
        raise ValueError("parity-game enumeration exceeds guard")
    order, local_size = factorial(m), factorial(m) ** 2
    size = local_size ** copies
    if size > max_dimension:
        raise ValueError("parity-game density matrices exceed dimension guard")
    hidden = hidden_involutions(m)
    known_local = pair_involution(m, hidden[0][0])
    effects = _parity_effects(m, copies, instrument, known_local)
    effect_sum_error = float(np.linalg.norm(sum(effect for _, _, effect in effects) - np.eye(size), "fro"))
    subsets = ((),) + _subsets(copies)
    signs = tuple(product((1, -1), repeat=copies))
    priors = [prod((1 + sign / order) / 2 for sign in epsilon) for epsilon in signs]
    flip = np.array([[0., 1.], [1., 0.]])
    correction = np.diag([1., -1.])
    a_size = 2 ** copies
    a_actions = {registers: tensor_product(flip if i in registers else np.eye(2) for i in range(copies))
                 for registers in subsets}
    indices = np.array(np.unravel_index(np.arange(size), (local_size,) * copies))
    rows = np.arange(size)
    null_child = np.zeros((2, 2))
    null_game_error = 0.
    for registers, sign, effect in effects:
        probability = float(np.trace(effect)) / size
        null_state = _fuse_qubit_density(probability * np.eye(a_size) / a_size, copies, registers)
        null_child += null_state if sign == 1 else correction @ null_state @ correction
        null_game_error += probability * sum(sign != prod(epsilon[i] for i in registers) for epsilon in signs) / len(signs)
    results = []
    for h in hidden:
        local = pair_involution(m, h[0])
        local_permutation = np.argmax(local, axis=0)
        permutations = {}
        for registers in subsets:
            changed = indices.copy()
            for i in registers:
                changed[i] = local_permutation[changed[i]]
            permutations[registers] = np.ravel_multi_index(changed, (local_size,) * copies)
        coefficients = [[float(np.sum(effect[rows, permutations[registers]])) / size for registers in subsets]
                        for _, _, effect in effects]
        child = np.zeros((2, 2))
        visibility_formula = 0.
        for (registers, sign, _), values in zip(effects, coefficients):
            branch = sum(value * a_actions[subset] for subset, value in zip(subsets, values)) / a_size
            fused = _fuse_qubit_density(branch, copies, registers)
            child += fused if sign == 1 else correction @ fused @ correction
            visibility_formula += sign * values[subsets.index(registers)]
        mistake, total_probability, normalization_error, min_probability = 0., 0., 0., 1.
        for epsilon, prior in zip(signs, priors):
            state = tensor_product((np.eye(local_size) + sign * local) / (local_size + sign * order)
                                   for sign in epsilon)
            normalization_error = max(normalization_error, abs(float(np.trace(state)) - 1))
            for registers, sign, effect in effects:
                conditional = float(np.sum(effect * state.T))
                probability = prior * conditional
                min_probability = min(min_probability, probability)
                total_probability += probability
                if sign != prod(epsilon[i] for i in registers):
                    mistake += probability
        target = (np.eye(2) + flip) / 2
        trace_error = float(np.sum(np.abs(np.linalg.eigvalsh(child - target))) / 2)
        results.append(dict(hidden=list(h[0]), game_mistake_probability=mistake,
                            coefficient_visibility=visibility_formula,
                            actual_child_trace_error=trace_error,
                            game_trace_error_discrepancy=abs(mistake - trace_error),
                            game_visibility_discrepancy=abs(1 - 2 * mistake - visibility_formula),
                            child_formula_error=float(np.linalg.norm(child - (np.eye(2) + visibility_formula * flip) / 2, "fro")),
                            conditional_state_normalization_error=normalization_error,
                            outcome_normalization_error=abs(total_probability - 1),
                            minimum_joint_probability=min_probability))
    return dict(m=m, copies=copies, instrument=instrument, pair_tensor_dimension=size,
                outcome_count=len(effects), distinct_subsets=len({registers for registers, _, _ in effects}),
                prior_sign_patterns=[list(epsilon) for epsilon in signs], prior_probabilities=priors,
                prior_normalization_error=abs(sum(priors) - 1), effect_sum_error=effect_sum_error,
                null_child_error=float(np.linalg.norm(null_child - np.eye(2) / 2, "fro")),
                null_game_mistake_probability=null_game_error, hidden_results=results,
                warning="Exact interface with bounded floating-point verification; it does not supply an efficient parity-prediction instrument.")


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
