import Fourier.PieriDetour
import Fourier.DiagramWindow

/-!
# Telescoping the horizontal-strip spectator products

In a fixed row the skew cells run from the old row length through
one less than the new length. The two spectator factors telescope in
opposite directions. Only the actual cell gaps and the denominators
at the outer boundaries must be nonzero. In particular a numerator
can vanish, and empty padded rows give the factor one.
-/

noncomputable section
namespace Fourier.Young.StripTelescoping
open Contents YoungDiagram PieriDetour
open scoped Classical

variable {L U : YoungDiagram} {n : ℕ}

theorem skew_mem {i j : ℕ} :
    (i,j) ∈ U.cells \ L.cells ↔ j ∈ Finset.Ico (L.rowLen i) (U.rowLen i) := by
  simp only [Finset.mem_sdiff, mem_cells, mem_iff_lt_rowLen, Finset.mem_Ico, not_lt, and_comm]

/-- Group the product over actual cells by row, reindexing each
fiber by the half-open interval of column indices. -/
theorem prod_rows {M : Type*} [CommMonoid M] (L : YoungDiagram) (pad : U.rowLen n = 0)
    (f : Cell → M) :
    ∏ d ∈ U.cells \ L.cells, f d =
      ∏ i : Fin n, ∏ j ∈ Finset.Ico (L.rowLen i.val) (U.rowLen i.val), f (i.val,j) := by
  have bounds : ∀ d ∈ U.cells \ L.cells, Prod.fst d ∈ Finset.range n := by
    rintro ⟨i,j⟩ hd
    exact Finset.mem_range.mpr (lt_of_not_ge fun h => by
      have := U.rowLen_anti n i h
      have := (Finset.mem_Ico.mp (skew_mem.mp hd)).2
      omega)
  rw [← Finset.prod_fiberwise_of_maps_to bounds,
    Fin.prod_univ_eq_prod_range
      (fun i => ∏ j ∈ Finset.Ico (L.rowLen i) (U.rowLen i), f (i,j)) n]
  refine Finset.prod_congr rfl fun i _ => ?_
  symm
  refine Finset.prod_bij (fun j _ => (i,j)) ?_ ?_ ?_ (fun _ _ => rfl)
  · exact fun j hj => Finset.mem_filter.mpr ⟨skew_mem.mpr hj, rfl⟩
  · exact fun _ _ _ _ he => congrArg Prod.snd he
  · rintro ⟨r,j⟩ hd
    obtain ⟨hm, he⟩ := Finset.mem_filter.mp hd
    change r = i at he
    subst r
    exact ⟨j,skew_mem.mp hm,rfl⟩

private theorem backward {a b : ℕ} (h : a ≤ b) (f A : ℕ → ℝ)
    (step : ∀ j ∈ Finset.Ico a b, f j * A (j+1) = A j) :
    (∏ j ∈ Finset.Ico a b, f j) * A b = A a := by
  induction b, h using Nat.le_induction with
  | base => simp
  | succ b hb ih =>
    rw [Finset.prod_Ico_succ_top hb, mul_assoc, step b (Finset.mem_Ico.mpr ⟨hb,by omega⟩)]
    exact ih fun j hj => step j (Finset.mem_Ico.mpr
      ⟨(Finset.mem_Ico.mp hj).1, (Finset.mem_Ico.mp hj).2.trans (Nat.lt_succ_self _)⟩)

private theorem forward {a b : ℕ} (h : a ≤ b) (f A : ℕ → ℝ)
    (step : ∀ j ∈ Finset.Ico a b, f j * A j = A (j+1)) :
    (∏ j ∈ Finset.Ico a b, f j) * A a = A b := by
  induction b, h using Nat.le_induction with
  | base => simp
  | succ b hb ih =>
    have hprev := ih fun j hj => step j (Finset.mem_Ico.mpr
      ⟨(Finset.mem_Ico.mp hj).1, (Finset.mem_Ico.mp hj).2.trans (Nat.lt_succ_self _)⟩)
    rw [Finset.prod_Ico_succ_top hb, mul_comm _ (f b), mul_assoc, hprev]
    exact step b (Finset.mem_Ico.mpr ⟨hb,by omega⟩)

theorem content_mk (i j : ℕ) : content (i,j) = (j : ℝ) - i := by
  simp [content]

/-- The coefficients at an output row are the product of the
old-to-new ratios of padded removable contents. -/
theorem row (strip : DiagramWindow.Horizontal L U) (pad : U.rowLen n = 0) (q : ℝ)
    (gaps : ∀ d ∈ U.cells \ L.cells, q - content d ≠ 0)
    (ends : ∀ i : Fin n, q - ((U.rowLen i.val : ℝ) - i.val - 1) ≠ 0) :
    (∏ d ∈ U.cells \ L.cells, (1 + 1 / (q - content d))) =
      ∏ i : Fin n, (q - ((L.rowLen i.val : ℝ) - i.val - 1)) /
        (q - ((U.rowLen i.val : ℝ) - i.val - 1)) := by
  rw [prod_rows L pad]
  refine Finset.prod_congr rfl fun i _ => (eq_div_iff (ends i)).mpr ?_
  refine backward (DiagramWindow.contained.mp strip.1 i.val)
    (fun j => 1 + 1 / (q - content (i.val,j)))
    (fun j => q - ((j : ℝ) - i.val - 1)) ?_
  intro j hj
  have h := gaps (i.val,j) (skew_mem.mpr hj)
  rw [content_mk] at h
  simp only [content_mk, Nat.cast_add, Nat.cast_one]
  rw [show (j : ℝ) + 1 - i.val - 1 = (j : ℝ) - i.val by ring,
    add_mul, div_mul_cancel₀ _ h]
  ring

/-- The coefficients at an input column use padded addable contents,
including the unoccupied bottom row. -/
theorem col (strip : DiagramWindow.Horizontal L U) (pad : U.rowLen n = 0) (p : ℝ)
    (gaps : ∀ d ∈ U.cells \ L.cells, p - content d ≠ 0)
    (ends : ∀ i : Fin (n+1), (L.rowLen i.val : ℝ) - i.val - p ≠ 0) :
    (∏ d ∈ U.cells \ L.cells, (1 - 1 / (p - content d))) =
      ∏ i : Fin (n+1), ((U.rowLen i.val : ℝ) - i.val - p) /
        ((L.rowLen i.val : ℝ) - i.val - p) := by
  have pad' : U.rowLen (n+1) = 0 := by
    have := U.rowLen_anti n (n+1) (by omega)
    omega
  rw [prod_rows L pad']
  refine Finset.prod_congr rfl fun i _ => (eq_div_iff (ends i)).mpr ?_
  refine forward (DiagramWindow.contained.mp strip.1 i.val)
    (fun j => 1 - 1 / (p - content (i.val,j)))
    (fun j => (j : ℝ) - i.val - p) ?_
  intro j hj
  have h := gaps (i.val,j) (skew_mem.mpr hj)
  rw [content_mk] at h
  simp only [content_mk, Nat.cast_add, Nat.cast_one]
  rw [show (j : ℝ) - i.val - p = -(p - ((j : ℝ) - i.val)) by ring,
    mul_neg, sub_mul, div_mul_cancel₀ _ h]
  ring

end Fourier.Young.StripTelescoping
