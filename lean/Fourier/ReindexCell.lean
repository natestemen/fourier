import Fourier.ContentSweep
import Fourier.WindowUnitary

/-!
# A singleton interlacing table is the Young cell

Identify the row and column contents, including the star. The two residue
products are invariant under the identification. Disjointness of addable
and removable contents rules out every forced pair, so the normalized
one-particle table is exactly the active cell of the content sweep.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents Cauchy SignedWindow.Data Triangular

variable {n : ℕ} (μ : Shape (n+1)) {α β : Type} [LinearOrder α] [LinearOrder β]
  [Fintype α] [Fintype β] (d : SignedWindow.Data α β)
  (r : Up μ ≃ β) (c : Option (Down μ) ≃ α)
  (hx : ∀ u, d.q (r u) = upX μ u) (hy : ∀ j, d.p (c j) = j.map (downY μ))

private theorem omit_diagonal {ι : Type} [Fintype ι] [DecidableEq ι] (i : ι) (f : ι → ℝ) :
    (∏ j, if i = j then 1 else f j) = ∏ j ∈ Finset.univ.erase i, f j := by
  rw [← Finset.filter_ne, Finset.prod_filter]
  simp only [ne_eq, ite_not]

include hx hy in
omit [LinearOrder α] in
private theorem reindex_row (u : Up μ) :
    d.fullRowSq (r u) = rowResidue (upX μ) (downY μ) u := by
  have hne (j : Down μ) : downY μ j ≠ upX μ u := (xy_ne μ u j).symm
  rw [fullRowSq, ← Equiv.prod_comp c (fun a => reducedGap (d.q (r u)) (d.p a)),
    ← Equiv.prod_comp r (d.rowGap (r u)), Fintype.prod_option]
  simp only [rowResidue, rowGap, hx, hy, Option.map_none, Option.map_some,
    reducedGap, Option.some.injEq, if_neg (hne _), reduceCtorEq, if_false,
    gap, one_mul, r.injective.eq_iff, omit_diagonal]

include hx hy in
omit [LinearOrder β] in
private theorem reindex_col (j : Down μ) :
    d.fullColSq (c (some j)) = colResidue (upX μ) (downY μ) j := by
  have hne (u : Up μ) : downY μ j ≠ upX μ u := (xy_ne μ u j).symm
  rw [fullColSq, ← Equiv.prod_comp r (fun b => reducedGap (d.q b) (d.p (c (some j)))),
    ← Equiv.prod_comp c (d.colGap (c (some j))), Fintype.prod_option]
  simp only [colResidue, columnSign, colGap, hx, hy, Option.map_none, Option.map_some,
    reducedGap, Option.some.injEq, if_neg (hne _), reduceCtorEq, if_false,
    gap, one_mul, neg_one_mul, c.injective.eq_iff, omit_diagonal]

omit [LinearOrder β] in
include hy in
private theorem reindex_star : d.fullColSq (c none) = 1 := by
  have hs : d.p (c none) = none := hy none
  have hc (i : α) : d.colGap (c none) i = 1 := by simp [colGap, hs]
  simp [fullColSq, columnSign, hc, hs, reducedGap, gap]

include hx hy in
/-- The relabeled one-particle operator is the content-only Young cell.
The statement makes no assumption about the ordering of the coordinates,
the supplied weights, or the interlacing of the ambient data. -/
theorem reindex_cell : d.normalized.particle.submatrix r c = byContent μ := by
  have no (u : Up μ) (j : Option (Down μ)) : d.p (c j) ≠ some (d.q (r u)) := by
    cases j with
    | none => simp [hy]
    | some j => simp [hy, hx, (xy_ne μ u j).symm]
  have hr (u : Up μ) : ¬ d.forceOut (r u) := by
    rintro ⟨a, ha⟩
    obtain ⟨j, rfl⟩ := c.surjective a
    exact no u j ha
  have hc (j : Option (Down μ)) : ¬ d.forceIn (c j) := by
    rintro ⟨b, hb⟩
    obtain ⟨u, rfl⟩ := r.surjective b
    exact no u j hb
  rw [byContent_eq, cell_eq_cauchy μ (upX_injective μ) (xy_ne μ)]
  change _ = Cauchy.matrix (upX μ) (downY μ)
    (fun i => Real.sqrt (rowResidue (upX μ) (downY μ) i))
    (fun j => Real.sqrt (colResidue (upX μ) (downY μ) j))
  ext i j
  have hn : d.normalized.p (c j) ≠ some (d.normalized.q (r i)) := no i j
  have hf : ¬ (d.normalized.forceOut (r i) ∨ d.normalized.forceIn (c j)) :=
    not_or.mpr ⟨hr i, hc j⟩
  rw [Matrix.submatrix_apply, particle, Matrix.of_apply, if_neg hn, if_neg hf]
  simp only [normalized]
  cases j with
  | none =>
    simp [matrix, reindex_row μ d r c hx hy, reindex_star μ d c hy, hy, bare]
  | some j =>
    simp [matrix, reindex_row μ d r c hx hy, reindex_col μ d r c hx hy,
      hy, hx, bare, div_eq_mul_inv, mul_assoc]

end Fourier.Young.Grid
