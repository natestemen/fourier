"""ULV factorization of A(λ) into explicitly counted Givens rotations.

The algorithm uses the low numerical ranks of off-diagonal blocks in a
hierarchically semiseparable matrix. It factors A ≈ Lᵀ·D·Rᵀ where L, R
are explicit products of Givens rotations and D = diag(±1), by an
orthogonal-ULV elimination:

  per level, per leaf of b active rows/columns:
  1. row-compress — SVD the leaf's off-diagonal block row; a LOCAL b×b
     rotation confines all off-leaf coupling to the trailing r rows
     (r = ε-rank, ~6–13);
  2. retire — the leading b−r rows now live entirely in the leaf's own
     columns and are orthonormal; a local column rotation maps them to ±e.
     Orthogonality of the full matrix then forces the partner columns to ±e
     automatically, so both retire;
  3. shrink — only r rows/columns per leaf stay active; recurse.

Expected result (δ = 1e-4, b = 32): rotation counts ≈ 10.1k / 21.3k / 45.3k
at k = 256 / 512 / 1024 versus k(k−1)/2 = 32.6k / 130.8k / 523.8k — i.e.
31% / 16% / 8.7% of the dense count, with per-doubling growth ≈ 2.1 (near
linear), at operator error ≈ 1e-4.
See ulv-note.md for the measured counts and ulv-proof.md for the draft bound.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from fourier.amatrix import (
    _a_matrix_from_contents_log,
    random_content_a_matrix,
    staircase_a_matrix,
)
from fourier.decompositions import givens_factor


def _apply_left(M, Q, rows, ops):
    """M[rows,:] ← Q·M[rows,:], Q decomposed into recorded Givens rotations.

    givens_factor gives Q = Gₙ···G₁·diag(signs): signs first, then gates."""
    gates, signs = givens_factor(Q)
    for t, s in enumerate(signs):
        if s < 0:
            M[rows[t], :] *= -1
            ops.append(("LS", rows[t]))
    for g in gates:
        i, j = rows[g.i], rows[g.j]
        c, s = np.cos(g.theta), np.sin(g.theta)
        Mi, Mj = M[i, :].copy(), M[j, :].copy()
        M[i, :] = c * Mi - s * Mj
        M[j, :] = s * Mi + c * Mj
        ops.append(("L", i, j, g.theta))


def _apply_right(M, W, cols, ops):
    """M[:,cols] ← M[:,cols]·W, W decomposed into recorded Givens rotations.

    W = Gₙ···G₁·diag(signs) applied from the right: Gₙ first, signs last."""
    gates, signs = givens_factor(W)
    for g in reversed(gates):
        i, j = cols[g.i], cols[g.j]
        c, s = np.cos(g.theta), np.sin(g.theta)
        Mi, Mj = M[:, i].copy(), M[:, j].copy()
        M[:, i] = c * Mi + s * Mj
        M[:, j] = -s * Mi + c * Mj
        ops.append(("R", i, j, g.theta))
    for t, s in enumerate(signs):
        if s < 0:
            M[:, cols[t]] *= -1
            ops.append(("RS", cols[t]))


def ulv_factor(A, b=32, delta=1e-4):
    """Reduce orthogonal A to ~diag(±1) by structured rotations.

    Returns (ops, M_final, count, rank_log): ops is the ordered transform
    list; count the number of Givens rotations; rank_log the per-level leaf
    ε-ranks.  The achievable circuit error is
    ‖A − Lᵀ·D·Rᵀ‖₂ = ‖M_final − diag(sign(diag))‖₂."""
    k = A.shape[0]
    M = A.copy()
    ops = []
    active_r = list(range(k))
    active_c = list(range(k))
    rank_log = []

    level = 0
    while len(active_r) > 2 * b:
        m = len(active_r)
        n_leaves = m // b
        bounds = [round(t * m / n_leaves) for t in range(n_leaves + 1)]
        new_r, new_c = [], []
        level_ranks = []

        for t in range(n_leaves):
            rows = active_r[bounds[t] : bounds[t + 1]]
            cols = active_c[bounds[t] : bounds[t + 1]]
            bb = len(rows)
            offcols = [c for c in active_c if c not in set(cols)]

            E = M[np.ix_(rows, offcols)]
            # thin SVD: U is bb×bb whenever E has ≥ bb columns; the default
            # full_matrices=True would build an (m−bb)² right factor we never
            # use — O(k³) accidental work at large k
            U, s, _ = np.linalg.svd(E, full_matrices=E.shape[1] < E.shape[0])
            r = int(np.sum(s > delta))
            level_ranks.append(r)
            if r >= bb:
                new_r += rows
                new_c += cols
                continue

            # 1. left null space of the off-diagonal block into the leading rows
            _apply_left(M, np.vstack([U[:, r:].T, U[:, :r].T]), rows, ops)

            # 2. retire the bb−r decoupled rows against the leaf columns
            d = bb - r
            W, _ = np.linalg.qr(M[np.ix_(rows[:d], cols)].T, mode="complete")
            _apply_right(M, W, cols, ops)

            new_r += rows[d:]
            new_c += cols[d:]

        rank_log.append((level, m, level_ranks))
        if len(new_r) == m:  # no leaf compressed; hand the rest to the dense finish
            break
        active_r, active_c = new_r, new_c
        level += 1

    # dense finish on the remaining active block: apply Gᵀ in reverse order
    gates, _ = givens_factor(M[np.ix_(active_r, active_c)])
    for g in reversed(gates):
        i, j = active_r[g.i], active_r[g.j]
        c, s = np.cos(-g.theta), np.sin(-g.theta)
        Mi, Mj = M[i, :].copy(), M[j, :].copy()
        M[i, :] = c * Mi - s * Mj
        M[j, :] = s * Mi + c * Mj
        ops.append(("L", i, j, -g.theta))

    count = sum(1 for op in ops if op[0] in ("L", "R"))
    return ops, M, count, rank_log


def factorization_error(M_final):
    """‖M_final − diag(sign(diag))‖₂ = ‖A − Lᵀ·D·Rᵀ‖₂."""
    return float(np.linalg.norm(M_final - np.diag(np.sign(np.diag(M_final))), 2))


def replay(table, sizes):
    """Recompute the selected rows of a saved sweep without rewriting it."""
    path = Path(__file__).resolve().parents[1] / "data" / f"ulv_{table}.csv"
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["k"]) in sizes]
    missing = set(sizes) - {int(row["k"]) for row in rows}
    if missing:
        raise ValueError(f"No {table} rows for sizes {sorted(missing)}")

    for row in rows:
        k = int(row["k"])
        if row["kind"] == "staircase":
            matrix = staircase_a_matrix(k)
        elif table == "accuracy":
            matrix = random_content_a_matrix(k, np.random.default_rng(11 * k))
        else:
            rng = np.random.default_rng(int(row["seed"]))
            profile = row["profile"]
            if profile == "heavy":
                gaps = rng.geometric(0.15, size=2 * k - 2)
            else:
                gaps = rng.integers(1, {"u3": 4, "u10": 11}[profile], size=2 * k - 2)
            seq = np.r_[0.0, np.cumsum(gaps)][::-1]
            matrix = _a_matrix_from_contents_log(seq[::2], seq[1::2])

        leaf = int(row.get("leaf", 32))
        delta = float(row.get("delta", 1e-4))
        _, final, count, _ = ulv_factor(matrix, b=leaf, delta=delta)
        error = factorization_error(final)
        case = (f"profile={row['profile']} seed={row['seed']}" if table == "scaling"
                else f"{row['kind']} leaf={leaf} delta={delta:g}")
        print(f"k={k} {case} rotations={count} (saved {row['rotations']}) "
              f"error={error:.5g} (saved {float(row['error']):.5g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--replay", choices=("scaling", "accuracy"),
                        help="use saved inputs and parameters for the selected sizes")
    parser.add_argument("--leaf", type=int)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--ranks", action="store_true", help="print per-level leaf ranks")
    args = parser.parse_args()

    if args.replay:
        if args.leaf is not None or args.delta is not None or args.ranks:
            parser.error("--replay uses saved settings and cannot take --leaf, --delta or --ranks")
        replay(args.replay, args.sizes or [512])
        return

    if args.leaf is None:
        args.leaf = 32
    if args.delta is None:
        args.delta = 1e-4
    rng = np.random.default_rng(1)
    print(f"leaf b = {args.leaf}, truncation δ = {args.delta}")
    print(f"{'target':>10} {'k':>5} {'rotations':>10} {'k(k-1)/2':>9} {'ratio':>6} {'err':>9}")
    prev = {}
    for k in args.sizes or [64, 128, 256, 512, 1024]:
        for label, A in [
            ("staircase", staircase_a_matrix(k)),
            ("generic", random_content_a_matrix(k, rng)),
        ]:
            ops, M_final, count, rank_log = ulv_factor(A, b=args.leaf, delta=args.delta)
            err = factorization_error(M_final)
            naive = k * (k - 1) // 2
            growth = f"  x{count / prev[label]:.2f}/doubling" if label in prev else ""
            print(
                f"{label:>10} {k:>5} {count:>10} {naive:>9} {count / naive:>6.2f} {err:>9.1e}{growth}"
            )
            prev[label] = count
            if args.ranks:
                for lvl, m, ranks in rank_log:
                    print(
                        f"       level {lvl}: m={m}, leaf ranks max {max(ranks)}, mean {np.mean(ranks):.1f}"
                    )


if __name__ == "__main__":
    main()
