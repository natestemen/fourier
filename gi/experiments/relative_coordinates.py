"""Explicit anchor-coordinate reduction of the GI coset-state symmetry.

The coordinate maps are exact reversible bijections on valid permutation
encodings.  Dense Fourier matrices below are small-instance verifiers, NOT
the polynomial quantum implementation.  A circuit can perform the maps by
reversible permutation arithmetic and apply one existing S_m QFT to the
anchor.  The remaining multiplicity-space support measurement is unresolved.
"""

from __future__ import annotations

from itertools import permutations, product
from math import factorial, sqrt

import numpy as np

from experiments.alternative_qft_probe import dimension, partitions, representation
from .pgm_probe import (compose, group_elements, hidden_involutions,
                          inverse, multiply, regular_matrix, tensor_product)


def to_relative(elements: tuple) -> tuple:
    """(a_i,b_i,c_i) -> (anchor, x_i anchor^-1, passive_i, c_i)."""
    if not elements:
        raise ValueError("at least one group element is required")
    active = tuple(b if c else a for a, b, c in elements)
    passive = tuple(a if c else b for a, b, c in elements)
    anchor = active[0]
    anchor_inverse = inverse(anchor)
    relative = tuple(compose(x, anchor_inverse) for x in active[1:])
    return anchor, relative, passive, tuple(c for _, _, c in elements)


def from_relative(coordinates: tuple) -> tuple:
    anchor, relative, passive, bits = coordinates
    if not bits or len(relative) + 1 != len(bits) or len(passive) != len(bits):
        raise ValueError("inconsistent relative-coordinate lengths")
    active = (anchor,) + tuple(compose(r, anchor) for r in relative)
    return tuple((y, x, c) if c else (x, y, c)
                 for x, y, c in zip(active, passive, bits))


def diagonal_action(elements: tuple, permutation: tuple) -> tuple:
    """U_s=R((s,e,0))^tensor t; right multiplication by (s^-1,e,0)."""
    identity = tuple(range(1, len(permutation) + 1))
    right_factor = (inverse(permutation), identity, 0)
    return tuple(multiply(x, right_factor) for x in elements)


def symmetric_fourier(m: int) -> tuple[np.ndarray, tuple]:
    """Full dense reference F[(lambda,i,j),s]=sqrt(d/N) rho_lambda(s)[i,j]."""
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError("m must be a positive integer")
    group = tuple(permutations(range(1, m + 1)))
    rows = tuple((shape, i, j) for shape in partitions(m)
                 for i, j in product(range(dimension(shape)), repeat=2))
    matrix = np.empty((len(group), len(group)))
    offset = 0
    for shape in partitions(m):
        d = dimension(shape)
        for column, s in enumerate(group):
            matrix[offset:offset + d * d, column] = sqrt(d / len(group)) * representation(shape, s).reshape(-1)
        offset += d * d
    return matrix, rows


def anchor_transform(m: int, copies: int, *, max_dimension: int = 512) -> tuple:
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError("m must be a positive integer")
    if not isinstance(copies, int) or isinstance(copies, bool) or copies < 1:
        raise ValueError("copies must be a positive integer")
    if (2 * factorial(m) ** 2) ** copies > max_dimension:
        raise ValueError("dense anchor transform exceeds dimension guard")
    elements = tuple(product(group_elements(m), repeat=copies))
    coordinates = tuple(to_relative(x) for x in elements)
    anchors = tuple(permutations(range(1, m + 1)))
    invariants = tuple(sorted(set(c[1:] for c in coordinates)))
    anchor_lookup = {x: i for i, x in enumerate(anchors)}
    invariant_lookup = {x: i for i, x in enumerate(invariants)}
    change = np.zeros((len(elements), len(elements)))
    for column, (anchor, *other) in enumerate(coordinates):
        row = anchor_lookup[anchor] * len(invariants) + invariant_lookup[tuple(other)]
        change[row, column] = 1
    fourier, rows = symmetric_fourier(m)
    return np.kron(fourier, np.eye(len(invariants))) @ change, elements, rows, len(invariants)


def erasure_factor(m: int, copies: int, shape: tuple, *, subgroup_degree: int | None = None,
                   max_dimension: int = 512) -> np.ndarray:
    """Dense S_H retaining the anchor's left coset z S_h and erasing S_h.

    Columns: (permutation pairs alpha, representation input j).
    Rows: (anchor coset, representation output i, relative/passive/bit data).
    This is a matrix verifier, not the efficient tagged state-preparation circuit.
    """
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError("m must be a positive integer")
    if not isinstance(copies, int) or isinstance(copies, bool) or copies < 1:
        raise ValueError("copies must be a positive integer")
    h = m if subgroup_degree is None else subgroup_degree
    if not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= m:
        raise ValueError("subgroup_degree must be between 1 and m")
    if shape not in partitions(m):
        raise ValueError("shape must be a partition of m")
    n, d, q = factorial(m), dimension(shape), 2 ** copies
    if (2 * n * n) ** copies > max_dimension:
        raise ValueError("dense erasure factor exceeds dimension guard")
    group = tuple(permutations(range(1, m + 1)))
    elements = tuple(product(group_elements(m), repeat=copies))
    invariants = tuple(sorted(set(to_relative(x)[1:] for x in elements)))
    invariant_lookup = {x: i for i, x in enumerate(invariants)}
    cosets = tuple(sorted(set(z[h:] for z in group)))
    coset_lookup = {x: i for i, x in enumerate(cosets)}
    pairs = tuple(product(tuple(product(group, repeat=2)), repeat=copies))
    matrices = {z: representation(shape, z) for z in group}
    factor = np.zeros((len(cosets) * d * len(invariants), len(pairs) * d))
    for alpha_index, alpha in enumerate(pairs):
        for bits in product((0, 1), repeat=copies):
            data = tuple((a, b, c) for (a, b), c in zip(alpha, bits))
            z, *other = to_relative(data)
            invariant_index = invariant_lookup[tuple(other)]
            coset_index = coset_lookup[z[h:]]
            for i, j in product(range(d), repeat=2):
                row = (coset_index * d + i) * len(invariants) + invariant_index
                factor[row, alpha_index * d + j] += matrices[z][i, j] / sqrt(q)
    return factor


def analyze(m: int, copies: int, *, max_dimension: int = 512) -> dict:
    transform, elements, rows, base_multiplicity = anchor_transform(m, copies, max_dimension=max_dimension)
    n, g = factorial(m), 2 * factorial(m) ** 2
    ambient, q = g ** copies, 2 ** copies
    rank = ambient / q
    candidates = tuple(tensor_product([(np.eye(g) + regular_matrix(m, h)) / 2] * copies)
                       for h in hidden_involutions(m))
    frame = sum(candidates)
    transformed = transform @ frame @ transform.T
    seed = transform @ candidates[0] @ transform.T
    transformed_candidates = tuple(transform @ candidate @ transform.T for candidate in candidates)
    alpha_keys = tuple(sorted(set(tuple((a, b) for a, b, _ in x) for x in elements)))
    alpha_lookup = {alpha: i for i, alpha in enumerate(alpha_keys)}
    seed_embedding = np.zeros((ambient, len(alpha_keys)))
    for row, data in enumerate(elements):
        seed_embedding[row, alpha_lookup[tuple((a, b) for a, b, _ in data)]] = 1 / sqrt(q)
    encoded_seed = transform @ seed_embedding
    blocks = []
    reconstructed = np.zeros_like(transformed)
    for shape in partitions(m):
        d = dimension(shape)
        positions = [i for i, row in enumerate(rows) if row[0] == shape]
        start = positions[0] * base_multiplicity
        stop = (positions[-1] + 1) * base_multiplicity
        multiplicity = d * base_multiplicity

        def arrange(block):
            # Fourier row ordering is (i,j,z); the acted-on irrep index is j.
            return block.reshape(d, d, base_multiplicity, d, d, base_multiplicity).transpose(
                1, 0, 2, 4, 3, 5).reshape(d, multiplicity, d, multiplicity)

        partial = np.einsum("imin->mn", arrange(seed[start:stop, start:stop]), optimize=True)
        marginal_error = max(float(np.linalg.norm(
            np.einsum("imin->mn", arrange(candidate[start:stop, start:stop])) - partial))
            for candidate in transformed_candidates)
        reduced_frame = (n / d) * partial
        expected = np.kron(np.eye(d), reduced_frame)
        actual = arrange(transformed[start:stop, start:stop]).reshape(d * multiplicity, d * multiplicity)
        # Restore original row ordering solely to check that off-label blocks vanish.
        restored = expected.reshape(d, d, base_multiplicity, d, d, base_multiplicity).transpose(
            1, 0, 2, 4, 3, 5).reshape(d * multiplicity, d * multiplicity)
        reconstructed[start:stop, start:stop] = restored
        spectrum = np.linalg.eigvalsh(reduced_frame)
        spectrum[np.abs(spectrum) < 1e-10] = 0
        trace = float(np.trace(reduced_frame))
        compressed_encoder = encoded_seed[start:stop]
        code_gram = compressed_encoder.T @ compressed_encoder
        p = d * d / n
        factor = erasure_factor(m, copies, shape, max_dimension=max_dimension)
        gram = factor.T @ factor
        domain = factor.shape[1]
        entrywise_absolute_norm = float(np.linalg.norm(np.abs(factor), 2))
        uniform_absolute_overlap = float(np.sum(np.abs(factor)) / sqrt(factor.shape[0] * domain))
        blocks.append({
            "shape": shape, "irrep_dimension": d, "multiplicity_dimension": multiplicity,
            "label_probability_null": d * multiplicity / ambient,
            "label_probability_nontrivial": d * trace / (n * rank),
            "plancherel_probability": d * d / n,
            "twirl_block_error": float(np.linalg.norm(actual - expected)),
            "max_candidate_marginal_difference": marginal_error,
            "frame_trace": trace, "frame_trace_formula": rank * d,
            "frame_second_moment": float(np.sum(reduced_frame * reduced_frame.T)),
            "frame_second_moment_formula": rank * d * (1 + (n - 1) / q),
            "multiplicity_support_fraction": float(np.count_nonzero(spectrum) / multiplicity),
            "support_fraction_upper_bound": min(1, n / q),
            "conditional_raw_stack_acceptance": float(np.sum(spectrum ** 2) / (n * trace)),
            "raw_stack_acceptance_formula": (1 + (n - 1) / q) / n,
            "explicit_factor_gram_error": float(np.linalg.norm(factor @ factor.T - reduced_frame)),
            "factor_column_norm_error": float(np.max(np.abs(np.sum(factor ** 2, axis=0) - 1))),
            "factor_row_norm_error": float(np.max(np.abs(np.sum(factor ** 2, axis=1) - n / q))),
            "factor_gram_mean_squared_defect": float(np.sum((gram - np.eye(domain)) ** 2) / domain),
            "factor_gram_defect_formula": (n - 1) / q,
            "factor_absolute_operator_norm": entrywise_absolute_norm,
            "factor_uniform_absolute_overlap": uniform_absolute_overlap,
            "factor_absolute_norm_lower_bound": sqrt(n),
            "compressed_encoder_mean": float(np.trace(code_gram) / rank),
            "compressed_encoder_mean_formula": p,
            "compressed_encoder_second_moment": float(np.sum(code_gram ** 2) / rank),
            "compressed_encoder_second_moment_formula": p * p + p * (1 - p) / q,
        })
    return {"m": m, "copies": copies, "ambient_dimension": ambient,
            "transform_unitarity_error": float(np.linalg.norm(transform @ transform.T - np.eye(ambient))),
            "full_twirl_reconstruction_error": float(np.linalg.norm(transformed - reconstructed)),
            "blocks": blocks,
            "warning": "Dense reference only; the residual multiplicity support test is not implemented."}
