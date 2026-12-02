"""Finite-size audit of a polar/PGM quotient and calibrated Grover compiler.

For B=S_m, m>=2, let Pi_(J,+/-) be the common +/- eigenspace projectors
of U_u on a nonempty subset J of T pair registers.  Set n=2^T-1,
M=(m!)^2/2, F=sum_(J,z) Pi_(J,z), alpha=n/M.  The formal Kraus stack
Pi_(J,z)/sqrt(alpha) has the desired signed-fusion output, but is NOT a
global isometry.  Its normalization on the promised states follows from
their maximally mixed B marginal, not from an operator-norm claim.

The actual polar/PGM effects are f(F)Pi_(J,z)f(F).  For the exact polar
choice f(lambda)=lambda^(-1/2) on support, failure is the kernel projector.
For the compiled choice take j=ceil(sqrt(M)), d=2j+1,
c=sqrt(M) sin(pi/(2d)), and
p(x)=sin[d arcsin(c sqrt(x/M))], x=lambda/alpha.
Then f(lambda)=p(lambda/alpha)/sqrt(lambda), with zero at lambda=0.
That kernel value is an algebraic convention only: every Pi annihilates
ker(F), so it does not alter the Kraus maps.  The Grover circuit is continuous
and uses no exact spectral-support measurement.
The physical raw stack is c Pi/sqrt(n), followed by j Grover iterations;
its failure effect is I-p(F/alpha)^2.  Failure outputs the null child state.

For each hidden u the resulting child visibility is
v_u=Tr(sum_(J,z) z E_(J,z) U_u^J)/D, D=(m!)^(2T), so its trace distance
from the positive child coset state is (1-v_u)/2.  Null inputs remain null.
The exact moment identity is Tr[(F/alpha-I)^2]/D=(M-1)/n.  Pointwise,
1+x-2sqrt(x)p(x)<=3(x-1)^2; hence the squared purification distance from
the formal stack is at most 3(M-1)/n.  This code audits those claims, but
does NOT establish the complete recursive runtime theorem or compile a
fault-tolerant circuit.  Floating-point ranks have the stated tolerance.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
import json
from math import comb, factorial, isqrt, pi, prod, sin, sqrt

import numpy as np
from scipy.linalg import eigh

from gi_nonabelian_quotient import anchor_scalar_basis, coordinate_permutation
from gi_pgm_probe import (group_elements, group_inverse, hidden_involutions,
                          multiply, regular_matrix, tensor_product)
from gi_product_batch_probe import pair_blocks, pair_involution


def _integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def calibration(mass: int) -> dict:
    """Stable scalar constants, including when the integer M exceeds float range."""
    _integer(mass, "mass")
    steps = isqrt(mass)
    steps += int(steps * steps < mass)
    degree = 2 * steps + 1
    theta = pi * float(Fraction(1, 2 * degree))
    sinc = sin(theta) / theta if theta else 1.0
    coefficient = sqrt(float(Fraction(mass, steps * steps))) * (pi / 2) * float(Fraction(steps, degree)) * sinc
    return dict(mass=mass, grover_iterations=steps, odd_degree=degree,
                dilution_coefficient=coefficient, calibration_angle=theta,
                stable_phase_scale=(pi / 2) * sinc,
                inverse_mass=float(Fraction(1, mass)))


def grover_amplitude(normalized_frame_eigenvalue, mass: int):
    """p(x), with x=F/alpha in [0,M]; no discontinuous kernel test is used."""
    constants = calibration(mass)
    x = np.asarray(normalized_frame_eigenvalue, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < 0) or float(np.max(x)) / (1 + 1e-10) > mass:
        raise ValueError("normalized eigenvalues must lie in [0,M]")
    raw = constants["dilution_coefficient"] * np.sqrt(x * constants["inverse_mass"])
    correction = np.ones_like(raw)
    np.divide(np.arcsin(raw), raw, out=correction, where=raw > 1e-150)
    phase = constants["stable_phase_scale"] * np.sqrt(x) * correction
    return np.sin(phase)


def scalar_audit(mass: int, *, points: int = 1001) -> dict:
    _integer(points, "points", 2)
    constants = calibration(mass)
    # Typical-scale points remain representable even for enormous M.
    endpoint = min(mass, 10000)
    x = np.unique(np.concatenate((np.linspace(0, endpoint, points), [0., 1., float(endpoint)])))
    amplitude = grover_amplitude(x, mass)
    distance = 1 + x - 2 * np.sqrt(x) * amplitude
    return dict(**constants, calibration_error=abs(float(grover_amplitude(1., mass)) - 1),
                dilution_bound_slack=pi / 4 - constants["dilution_coefficient"],
                max_pointwise_bound_violation=float(np.max(distance - 3 * (x - 1) ** 2)),
                checked_points=len(x), checked_endpoint=endpoint,
                warning="A numerical scalar check; the global inequality is proved analytically.")


def _subsets(copies):
    return tuple(registers for size in range(1, copies + 1) for registers in combinations(range(copies), size))


def _embed_basis(basis, dimensions, registers):
    inactive = tuple(i for i in range(len(dimensions)) if i not in registers)
    order = registers + inactive
    inactive_dimension = prod(dimensions[i] for i in inactive)
    value = np.kron(basis, np.eye(inactive_dimension))
    ordered_dimensions = tuple(dimensions[i] for i in order)
    axes = tuple(order.index(i) for i in range(len(dimensions))) + (len(dimensions),)
    return value.reshape(ordered_dimensions + (value.shape[1],)).transpose(axes).reshape(prod(dimensions), value.shape[1])


class FourierProjectors:
    def __init__(self, m, max_dimension, tolerance):
        self.m, self.order = m, factorial(m)
        self.blocks = pair_blocks(m)
        self.max_dimension, self.tolerance = max_dimension, tolerance
        if self.order * sum(block.degree ** 2 for block in self.blocks) > 8_000_000:
            raise ValueError("local action cache exceeds entry guard")
        self.local = tuple(tuple(block.irrep.matrix(h) for h in hidden_involutions(m)) for block in self.blocks)
        self.cache = {}
        self.entries = 0

    def active_bases(self, labels):
        if labels not in self.cache:
            size = prod(self.blocks[i].degree for i in labels)
            if size > self.max_dimension:
                raise ValueError("active projector exceeds dimension guard")
            average = sum(tensor_product(self.local[i][u] for i in labels) for u in range(self.order)) / self.order
            values, vectors = eigh((average + average.T) / 2, check_finite=False, driver="evr")
            bases = (vectors[:, np.abs(values - 1) < self.tolerance],
                     vectors[:, np.abs(values + 1) < self.tolerance])
            self.entries += sum(b.size for b in bases)
            if self.entries > 8_000_000:
                raise ValueError("projector basis cache exceeds entry guard")
            self.cache[labels] = bases
        return self.cache[labels]

    def terms(self, labels):
        dimensions = tuple(self.blocks[i].degree for i in labels)
        result = []
        for registers in _subsets(len(labels)):
            for sign, basis in zip((1, -1), self.active_bases(tuple(labels[i] for i in registers))):
                if basis.shape[1]:
                    result.append((registers, sign, _embed_basis(basis, dimensions, registers)))
        return result

    def action(self, labels, registers, hidden, matrix):
        value = tensor_product(self.local[label][hidden] if i in registers else np.eye(self.blocks[label].degree)
                               for i, label in enumerate(labels))
        return value @ matrix


def _block_metrics(size, terms, action, hidden_count, copies, mass, tolerance):
    count, alpha = 2 ** copies - 1, (2 ** copies - 1) / mass
    frame = np.zeros((size, size))
    for _, _, basis in terms:
        frame += basis @ basis.T
    values, vectors = eigh((frame + frame.T) / 2, check_finite=False, driver="evr")
    cutoff = tolerance * max(1., float(values[-1]))
    if values[0] < -10 * cutoff or values[-1] > count + 10 * cutoff:
        raise ArithmeticError("invalid positive projector sum spectrum")
    positive = values > cutoff
    clipped = np.maximum(values, 0)
    clipped[~positive] = 0
    x = clipped / alpha
    amplitude = grover_amplitude(x, mass)
    inverse = np.zeros(size)
    inverse[positive] = 1 / np.sqrt(clipped[positive])
    polar = (vectors * inverse) @ vectors.T
    grover = (vectors * (amplitude * inverse)) @ vectors.T
    polar_sum, grover_sum = np.zeros_like(frame), np.zeros_like(frame)
    polar_visibility = np.zeros(hidden_count)
    grover_visibility = np.zeros(hidden_count)
    formal_visibility = np.zeros(hidden_count)
    eigenrelation_error = 0.
    for registers, sign, basis in terms:
        p, g = polar @ basis, grover @ basis
        polar_sum += p @ p.T
        grover_sum += g @ g.T
        for hidden in range(hidden_count):
            acted_basis = action(registers, hidden, basis)
            formal_visibility[hidden] += sign * np.sum(basis * acted_basis) / alpha
            polar_visibility[hidden] += sign * np.sum(p * action(registers, hidden, p))
            grover_visibility[hidden] += sign * np.sum(g * action(registers, hidden, g))
            eigenrelation_error = max(eigenrelation_error, float(np.linalg.norm(acted_basis - sign * basis, "fro")))
    expected_polar = vectors[:, positive] @ vectors[:, positive].T
    expected_grover = (vectors * amplitude ** 2) @ vectors.T
    norm_distance = 1 + x - 2 * np.sqrt(x) * amplitude
    return dict(dimension=size, frame_trace=float(np.trace(frame)), frame_squared_trace=float(np.sum(frame * frame.T)),
                discarded_positive_frame_trace=float(np.sum(np.maximum(values[~positive], 0))),
                relative_gram_defect_trace=float(np.sum((x - 1) ** 2)),
                polar_distance_squared_trace=float(np.sum((1 - np.sqrt(x)) ** 2)),
                grover_distance_squared_trace=float(np.sum(norm_distance)),
                polar_success_trace=int(np.count_nonzero(positive)), grover_success_trace=float(np.sum(amplitude ** 2)),
                formal_visibility_trace=formal_visibility, polar_visibility_trace=polar_visibility,
                grover_visibility_trace=grover_visibility,
                formal_eigenrelation_error=eigenrelation_error,
                polar_effect_sum_error=float(np.linalg.norm(polar_sum - expected_polar, "fro")),
                grover_effect_sum_error=float(np.linalg.norm(grover_sum - expected_grover, "fro")),
                grover_failure_min_eigenvalue=float(np.min(1 - amplitude ** 2)),
                pointwise_bound_max_violation=float(np.max(norm_distance - 3 * (x - 1) ** 2)))


def _summarize(m, copies, totals, maxima, covered, expected, blocks, tolerance):
    mass, count = factorial(m) ** 2 // 2, 2 ** copies - 1
    alpha, variance = count / mass, (mass - 1) / count
    if covered != expected:
        raise ArithmeticError("incomplete Fourier coverage")
    result = dict(m=m, copies=copies, pair_dimension=factorial(m) ** 2, ambient_dimension=expected,
                  mass=mass, subset_count=count, mean_frame_eigenvalue=alpha,
                  complete_coverage=True, block_count=blocks, calibration=calibration(mass),
                  relative_gram_variance=float(totals["relative_gram_defect_trace"] / expected),
                  relative_gram_variance_formula=variance,
                  frame_trace_formula_error=abs(totals["frame_trace"] / expected - alpha),
                  frame_second_moment_formula_error=abs(totals["frame_squared_trace"] / expected - alpha ** 2 * (1 + variance)),
                  polar_squared_purification_distance=totals["polar_distance_squared_trace"] / expected,
                  grover_squared_purification_distance=totals["grover_distance_squared_trace"] / expected,
                  grover_squared_distance_upper_bound=3 * variance,
                  polar_good_probability=totals["polar_success_trace"] / expected,
                  grover_good_probability=totals["grover_success_trace"] / expected,
                  grover_trace_error_upper_bound=min(1., sqrt(3 * variance)),
                  discarded_positive_frame_weight=totals["discarded_positive_frame_trace"] / (alpha * expected),
                  spectral_tolerance=tolerance, **maxima)
    for name in ("formal", "polar", "grover"):
        visibilities = np.asarray(totals[name + "_visibility_trace"]) / expected
        result[name + "_visibility_by_hidden"] = visibilities.tolist()
        result[name + "_trace_error_by_hidden"] = ((1 - visibilities) / 2).tolist()
    result["warning"] = "Dense scalar/matrix audit only; the complete recursive runtime and finite-gate compiler are separate claims."
    return result


def _accumulate(accumulator, block, weight):
    totals, maxima = accumulator
    for key, value in block.items():
        if key.endswith("_trace"):
            totals[key] = totals.get(key, 0) + weight * value
        elif key != "dimension":
            if key == "grover_failure_min_eigenvalue":
                maxima[key] = min(maxima.get(key, 1.), value)
            else:
                maxima[key] = max(maxima.get(key, 0.), value)


def analyze(m: int, copies: int, *, max_dimension: int = 1600,
            max_label_multisets: int = 10000, max_subsets: int = 1023,
            spectral_tolerance: float = 1e-10) -> dict:
    for name, value in (("m", m), ("copies", copies), ("max_dimension", max_dimension),
                        ("max_label_multisets", max_label_multisets), ("max_subsets", max_subsets)):
        _integer(value, name, 2 if name == "m" else 1)
    if not 0 < spectral_tolerance < 1e-3:
        raise ValueError("invalid spectral_tolerance")
    count = 2 ** copies - 1
    if count > max_subsets:
        raise ValueError("subset enumeration exceeds count guard")
    blocks = pair_blocks(m)
    largest = max(b.degree for b in blocks) ** copies
    multisets = comb(len(blocks) + copies - 1, copies)
    if largest > max_dimension or multisets > max_label_multisets:
        raise ValueError("complete Fourier enumeration exceeds guard; no sectors dropped")
    factory = FourierProjectors(m, max_dimension, spectral_tolerance)
    totals, maxima, covered = {}, {}, 0
    for labels in combinations_with_replacement(range(len(blocks)), copies):
        size = prod(blocks[i].degree for i in labels)
        orbit = factorial(copies) // prod(factorial(c) for c in Counter(labels).values())
        weight = orbit * prod(blocks[i].multiplicity for i in labels)
        terms = factory.terms(labels)
        block = _block_metrics(size, terms, lambda registers, hidden, matrix:
                               factory.action(labels, registers, hidden, matrix),
                               factory.order, copies, factory.order ** 2 // 2, spectral_tolerance)
        _accumulate((totals, maxima), block, weight)
        covered += weight * size
    return _summarize(m, copies, totals, maxima, covered, factorial(m) ** (2 * copies), multisets, spectral_tolerance)


def _full_terms(m, copies):
    n, pair_size = factorial(m), factorial(m) ** 2
    const = anchor_scalar_basis(m)[:, :2]
    cache = {}
    terms = []
    for registers in _subsets(copies):
        active = len(registers)
        if active not in cache:
            r = n ** (active - 1)
            mapped = coordinate_permutation(m, active)
            bases = []
            for sign in (1, -1):
                columns = []
                for x in range(r):
                    if sign == 1:
                        column = np.zeros(r * r)
                        column[x * r + x] = 1
                        columns.append(column)
                    for y in range(x + 1, r):
                        column = np.zeros(r * r)
                        column[x * r + y], column[y * r + x] = 1 / sqrt(2), sign / sqrt(2)
                        columns.append(column)
                relative = np.column_stack(columns) if columns else np.zeros((r * r, 0))
                bases.append(np.kron(const, relative)[mapped])
            cache[active] = bases
        for sign, basis in zip((1, -1), cache[active]):
            if basis.shape[1]:
                terms.append((registers, sign, _embed_basis(basis, (pair_size,) * copies, registers)))
    return terms


def dense_reference(m: int, copies: int, *, max_dimension: int = 1600,
                    spectral_tolerance: float = 1e-10) -> dict:
    _integer(m, "m", 2)
    _integer(copies, "copies")
    _integer(max_dimension, "max_dimension")
    if not np.isfinite(spectral_tolerance) or not 0 < spectral_tolerance < 1e-3:
        raise ValueError("invalid spectral_tolerance")
    n, local_size = factorial(m), factorial(m) ** 2
    size = local_size ** copies
    if size > max_dimension:
        raise ValueError("full pair-space reference exceeds dimension guard")
    terms = _full_terms(m, copies)
    local_permutations = tuple(np.argmax(pair_involution(m, h[0]), axis=0) for h in hidden_involutions(m))
    indices = np.array(np.unravel_index(np.arange(size), (local_size,) * copies))
    cache = {}
    def action(registers, hidden, matrix):
        key = (registers, hidden)
        if key not in cache:
            changed = indices.copy()
            for register in registers:
                changed[register] = local_permutations[hidden][changed[register]]
            cache[key] = np.ravel_multi_index(changed, (local_size,) * copies)
        return matrix[cache[key]]  # every U_u^J is an involutive permutation
    block = _block_metrics(size, terms, action, n, copies, n * n // 2, spectral_tolerance)
    totals, maxima = {}, {}
    _accumulate((totals, maxima), block, 1)
    return _summarize(m, copies, totals, maxima, size, size, 1, spectral_tolerance)


def tiny_grover_reference() -> dict:
    """Independent Halmos unitary and signed two-projector Grover iterations."""
    m, copies, mass = 2, 1, 2
    terms = _full_terms(m, copies)
    size, count = 4, 1
    constants = calibration(mass)
    projectors = [basis @ basis.T for _, _, basis in terms]
    raw = constants["dilution_coefficient"] * np.concatenate(projectors, axis=0) / sqrt(count)
    output = raw.shape[0]
    def root(matrix):
        values, vectors = eigh((matrix + matrix.T) / 2)
        return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    unitary = np.block([[raw, root(np.eye(output) - raw @ raw.T)],
                       [root(np.eye(size) - raw.T @ raw), -raw.T]])
    input_projector = np.diag([1.] * size + [0.] * output)
    good_projector = np.diag([1.] * output + [0.] * size)
    reflection_i = 2 * input_projector - np.eye(size + output)
    reflection_g = 2 * good_projector - np.eye(size + output)
    iterate = -unitary @ reflection_i @ unitary.T @ reflection_g
    actual = np.linalg.matrix_power(iterate, constants["grover_iterations"]) @ unitary[:, :size]
    frame = sum(projectors)
    values, vectors = eigh(frame)
    f = np.zeros(size)
    positive = values > 1e-10
    f[positive] = grover_amplitude(values[positive] / (count / mass), mass) / np.sqrt(values[positive])
    filter_matrix = (vectors * f) @ vectors.T
    expected_good = np.concatenate([p @ filter_matrix for p in projectors], axis=0)
    return dict(unitary_error=float(np.linalg.norm(unitary.T @ unitary - np.eye(size + output), "fro")),
                amplified_isometry_error=float(np.linalg.norm(actual.T @ actual - np.eye(size), "fro")),
                good_amplitude_error=float(np.linalg.norm(actual[:output] - expected_good, "fro")),
                grover_iterations=constants["grover_iterations"], raw_stack_norm=float(np.linalg.norm(raw, 2)))


def child_channel_reference(copies: int = 2, *, max_dimension: int = 1100) -> dict:
    """Independent actual child density matrices for A=B=S2 and T=1 or2.

    Uses the full parent density matrix, traces B with the effect, fuses
    selected A registers with an explicit permutation unitary, corrects
    the known sign, and sends the failure branch to the maximally mixed
    child.  This also checks null inputs, not only the visibility formula.
    """
    _integer(copies, "copies")
    if copies not in (1, 2):
        raise ValueError("child reference supports one or two copies")
    _integer(max_dimension, "max_dimension")
    child_size, pair_size, mass = 8, 4, 2
    full_size = (child_size * pair_size) ** copies
    if full_size > max_dimension:
        raise ValueError("full child-channel reference exceeds dimension guard")
    b_size, a_size = pair_size ** copies, child_size ** copies
    terms = _full_terms(2, copies)
    frame = sum(basis @ basis.T for _, _, basis in terms)
    values, vectors = eigh(frame)
    positive = values > 1e-10
    alpha = (2 ** copies - 1) / mass
    filters = {}
    for name in ("polar", "grover"):
        diagonal = np.zeros(b_size)
        diagonal[positive] = 1 / np.sqrt(values[positive])
        if name == "grover":
            diagonal[positive] *= grover_amplitude(values[positive] / alpha, mass)
        filters[name] = (vectors * diagonal) @ vectors.T
    elements = group_elements(2)
    phase = np.diag([(-1) ** element[2] for element in elements])
    fusion = np.zeros((child_size ** 2, child_size ** 2))
    lookup = {element: i for i, element in enumerate(elements)}
    for i, j in product(range(child_size), repeat=2):
        relative = lookup[multiply(elements[j], group_inverse(elements[i]))]
        fusion[i * child_size + relative, i * child_size + j] = 1
    results = {}
    for method, filter_matrix in filters.items():
        effects = [(registers, sign, (filter_matrix @ basis) @ (filter_matrix @ basis).T)
                   for registers, sign, basis in terms]
        failure = 1 - sum(float(np.trace(effect)) for _, _, effect in effects) / b_size
        max_error = null_error = trace_error = 0.
        distances = []
        for null in (False, True):
            for hidden_a, hidden_b in product(hidden_involutions(2), repeat=2):
                child_action = regular_matrix(2, hidden_a)
                b_action = pair_involution(2, hidden_b[0])
                single = (np.eye(child_size * pair_size) + np.kron(child_action, b_action)) / (child_size * pair_size)
                joint = np.eye(full_size) / full_size if null else tensor_product([single] * copies)
                shape = (child_size, pair_size) * copies * 2
                axes = (tuple(2 * i for i in range(copies)) + tuple(2 * i + 1 for i in range(copies))
                        + tuple(2 * copies + 2 * i for i in range(copies))
                        + tuple(2 * copies + 2 * i + 1 for i in range(copies)))
                arranged = joint.reshape(shape).transpose(axes).reshape(a_size, b_size, a_size, b_size)
                output = failure * np.eye(child_size) / child_size
                visibility = 0.
                for registers, sign, effect in effects:
                    conditional_a = np.einsum("ji,aibj->ab", effect, arranged, optimize=True)
                    if copies == 1:
                        reduced = conditional_a
                    elif len(registers) == 2:
                        reduced = np.einsum("aibi->ab", (fusion @ conditional_a @ fusion.T).reshape(
                            child_size, child_size, child_size, child_size))
                    elif registers == (0,):
                        reduced = np.einsum("aibi->ab", conditional_a.reshape((child_size,) * 4))
                    else:
                        reduced = np.einsum("iaib->ab", conditional_a.reshape((child_size,) * 4))
                    if sign == -1:
                        reduced = phase @ reduced @ phase
                    output += reduced
                    action = tensor_product(b_action if i in registers else np.eye(pair_size) for i in range(copies))
                    visibility += sign * np.sum(effect * action.T) / b_size
                predicted = np.eye(child_size) / child_size if null else (np.eye(child_size) + visibility * child_action) / child_size
                max_error = max(max_error, float(np.linalg.norm(output - predicted, "fro")))
                trace_error = max(trace_error, abs(float(np.trace(output)) - 1))
                if null:
                    null_error = max(null_error, float(np.linalg.norm(output - np.eye(child_size) / child_size, "fro")))
                else:
                    target = (np.eye(child_size) + child_action) / child_size
                    distances.append(float(np.sum(np.abs(eigh(output - target, eigvals_only=True)))) / 2)
        results[method] = dict(child_visibility_formula_error=max_error, null_output_error=null_error,
                               trace_error=trace_error, hidden_trace_distances=distances,
                               failure_probability=failure)
    return dict(copies=copies, full_parent_dimension=full_size, methods=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--copies", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(analyze(args.m, args.copies), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
