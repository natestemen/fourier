import Fourier.FullResidue

/-!
# Cancel the coincident pairs in a full residue table

Separate matched labels, free finite nodes and the single star. Each
coincident pair contributes the same nonzero factor to numerator and
denominator at a free coordinate. No ordering or limit argument enters
the cancellation.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open Triangular

variable {α β : Type} (d : Data α β)

abbrev Forced := {a : α // d.forceIn a}
abbrev X := {b : β // ¬ d.forceOut b}
abbrev Y := {a : α // ¬ d.forceIn a ∧ d.p a ≠ none}

def nodeX (i : d.X) := d.q i.val
def nodeY (j : d.Y) := (d.p j.val).getD 0

def wire (w : d.Forced) : β := Classical.choose w.property

theorem wire_eq (w : d.Forced) : d.p w.val = some (d.q (d.wire w)) := Classical.choose_spec w.property

theorem wire_ne (i : d.X) (w : d.Forced) : i.val ≠ d.wire w := fun he =>
  i.property ⟨w.val, by rw [he, d.wire_eq]⟩

theorem y_eq (j : d.Y) : d.p j.val = some (d.nodeY j) := by
  unfold nodeY
  cases h : d.p j.val with
  | none => exact (j.property.2 h).elim
  | some t => rfl

theorem xy (i : d.X) (j : d.Y) : d.nodeX i ≠ d.nodeY j := by
  intro he
  exact i.property ⟨j.val,(d.y_eq j).trans (congrArg some he.symm)⟩

/-- A shifted list may acquire lower ties. Its free Cauchy block
only needs distinct nodes within each side. -/
structure DistinctNodes : Prop where
  injective : Function.Injective d.q
  inputDistinct : Function.Injective d.p

/-- Residues on coincident wires are never used in the free block. -/
structure FreeWeights [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β] where
  card : Fintype.card α = Fintype.card β
  star : α
  isStar : d.p star = none
  rowPos : ∀ b, ¬ d.forceOut b → 0 < d.fullRowSq b
  colPos : ∀ a, ¬ d.forceIn a → 0 < d.fullColSq a
  row : ∀ b, ¬ d.forceOut b → d.row b = Real.sqrt (d.fullRowSq b)
  col : ∀ a, ¬ d.forceIn a → d.col a = Real.sqrt (d.fullColSq a)

variable (g : d.DistinctNodes)

include g in
theorem x_inj : Function.Injective d.nodeX := fun _ _ h => Subtype.ext (g.injective h)

include g in
theorem y_inj : Function.Injective d.nodeY := by
  intro i j h
  apply Subtype.ext
  apply g.inputDistinct
  rw [d.y_eq, d.y_eq, h]

def splitRows (g : d.DistinctNodes) : (d.Forced ⊕ d.X) ≃ β := by
  refine Equiv.ofBijective (Sum.elim d.wire Subtype.val) ⟨?_, ?_⟩
  · rintro (w|i) (z|j) h
    · change d.wire w = d.wire z at h
      exact congrArg Sum.inl (Subtype.ext (g.inputDistinct (by rw [d.wire_eq, d.wire_eq, h])))
    · exact (d.wire_ne j w h.symm).elim
    · exact (d.wire_ne i z h).elim
    · exact congrArg Sum.inr (Subtype.ext h)
  · intro b
    by_cases hb : d.forceOut b
    · obtain ⟨a,ha⟩ := hb
      let w : d.Forced := ⟨a,b,ha⟩
      exact ⟨.inl w, g.injective (Option.some.inj ((d.wire_eq w).symm.trans ha))⟩
    · exact ⟨.inr ⟨b,hb⟩,rfl⟩

variable [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β] (f : d.FreeWeights)

def freeCol (f : d.FreeWeights) : Option d.Y → α
  | none => f.star
  | some j => j.val

theorem free_not_forced (j : Option d.Y) : ¬ d.forceIn (d.freeCol f j) := by
  cases j with
  | none =>
    rintro ⟨b,hb⟩
    simp [freeCol, f.isStar] at hb
  | some j => exact j.property.1

theorem freeCol_inj : Function.Injective (d.freeCol f) := by
  rintro (_|i) (_|j) h
  · rfl
  · exact (j.property.2 ((congrArg d.p h.symm).trans f.isStar)).elim
  · exact (i.property.2 ((congrArg d.p h).trans f.isStar)).elim
  · exact congrArg some (Subtype.ext h)

def splitCols (g : d.DistinctNodes) (f : d.FreeWeights) : (d.Forced ⊕ Option d.Y) ≃ α := by
  refine Equiv.ofBijective (Sum.elim Subtype.val (d.freeCol f)) ⟨?_, ?_⟩
  · rintro (w|i) (z|j) h
    · exact congrArg Sum.inl (Subtype.ext h)
    · change w.val = d.freeCol f j at h
      exact (d.free_not_forced f j (h ▸ w.property)).elim
    · change d.freeCol f i = z.val at h
      exact (d.free_not_forced f i (h.symm ▸ z.property)).elim
    · exact congrArg Sum.inr (d.freeCol_inj f h)
  · intro a
    by_cases ha : d.forceIn a
    · exact ⟨.inl ⟨a,ha⟩,rfl⟩
    by_cases h : d.p a = none
    · exact ⟨.inr none, g.inputDistinct (f.isStar.trans h.symm)⟩
    · exact ⟨.inr (some ⟨a,ha,h⟩),rfl⟩

include g f in
theorem free_card : Fintype.card d.X = Fintype.card d.Y + 1 := by
  have h := (Fintype.card_congr (d.splitRows g)).trans
    (f.card.symm.trans (Fintype.card_congr (d.splitCols g f)).symm)
  simpa only [Fintype.card_sum, Fintype.card_option, Nat.add_right_inj] using h

omit [LinearOrder α] [LinearOrder β] in
include g in
theorem prod_rows (u : β → ℝ) :
    (∏ b, u b) = (∏ w : d.Forced, u (d.wire w)) * ∏ i : d.X, u i.val := by
  rw [← Equiv.prod_comp (d.splitRows g), Fintype.prod_sum_type]
  rfl

include g f in
theorem prod_cols (u : α → ℝ) :
    (∏ a, u a) = (∏ w : d.Forced, u w.val) * (u f.star * ∏ j : d.Y, u j.val) := by
  rw [← Equiv.prod_comp (d.splitCols g f), Fintype.prod_sum_type, Fintype.prod_option]
  rfl

private theorem prod_skip {ι : Type} [Fintype ι] [DecidableEq ι] (i : ι) (u : ι → ℝ) :
    (∏ j, if i = j then 1 else u j) = ∏ j ∈ Finset.univ.erase i, u j := by
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i), if_pos rfl, one_mul]
  exact Finset.prod_congr rfl fun j hj => if_neg (Finset.mem_erase.mp hj).1.symm

include g f in
theorem row_residue (i : d.X) :
    d.row i.val ^ 2 = (∏ j : d.Y, (d.nodeX i - d.nodeY j)) /
      ∏ r ∈ Finset.univ.erase i, (d.nodeX i - d.nodeX r) := by
  have paired (w : d.Forced) :
      reducedGap (d.q i.val) (d.p w.val) = d.rowGap i.val (d.wire w) := by
    simp [reducedGap, d.wire_eq, rowGap, gap, d.wire_ne i w, g.injective.eq_iff,
      (d.wire_ne i w).symm]
  have residual (j : d.Y) :
      reducedGap (d.q i.val) (d.p j.val) = d.nodeX i - d.nodeY j := by
    have hn : d.nodeY j ≠ d.q i.val := (d.xy i j).symm
    simp [reducedGap, d.y_eq, hn, gap, nodeX]
  have denom (r : d.X) :
      d.rowGap i.val r.val = if i = r then 1 else d.nodeX i - d.nodeX r := by
    simp [rowGap, nodeX, Subtype.val_inj]
  have ne : (∏ w : d.Forced, d.rowGap i.val (d.wire w)) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun w _ => d.rowGap_ne g.injective _ _
  rw [f.row _ i.property, Real.sq_sqrt (f.rowPos _ i.property).le, fullRowSq,
    d.prod_cols g f, d.prod_rows g]
  simp_rw [paired, residual, denom, f.isStar, show reducedGap (d.q i.val) none = 1 by
    simp [reducedGap, gap], one_mul, prod_skip, mul_div_mul_left _ _ ne]

include g f in
theorem col_residue (j : d.Y) :
    d.col j.val ^ 2 = -(∏ i : d.X, (d.nodeX i - d.nodeY j)) /
      ∏ t ∈ Finset.univ.erase j, (d.nodeY t - d.nodeY j) := by
  have paired (w : d.Forced) :
      reducedGap (d.q (d.wire w)) (d.p j.val) = d.colGap j.val w.val := by
    have neq : j.val ≠ w.val := fun e => j.property.1 (e.symm ▸ w.property)
    have hn : d.nodeY j ≠ d.q (d.wire w) :=
      fun e => j.property.1 ⟨_,(d.y_eq j).trans (congrArg some e)⟩
    simp [reducedGap, colGap, neq, d.wire_eq, d.y_eq, hn, gap]
  have residual (i : d.X) : reducedGap (d.q i.val) (d.p j.val) = d.nodeX i - d.nodeY j := by
    have hn : d.nodeY j ≠ d.q i.val := (d.xy i j).symm
    simp [reducedGap, d.y_eq, hn, gap, nodeX]
  have denom (t : d.Y) :
      d.colGap j.val t.val = if j = t then 1 else d.nodeY t - d.nodeY j := by
    simp [colGap, d.y_eq, Subtype.val_inj]
  have ne : (∏ w : d.Forced, d.colGap j.val w.val) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun w _ => d.colGap_ne g.inputDistinct _ _
  have star : d.colGap j.val f.star = 1 := by simp [colGap, f.isStar, d.y_eq]
  have sign : d.columnSign j.val = -1 := if_neg j.property.2
  rw [f.col _ j.property.1, Real.sq_sqrt (f.colPos _ j.property.1).le, fullColSq,
    d.prod_rows g, d.prod_cols g f, sign, star, one_mul]
  simp_rw [paired, residual, denom, prod_skip]
  rw [neg_one_mul, ← mul_neg, mul_div_mul_left _ _ ne]

theorem unit_star : d.col f.star = 1 := by
  have hn : ¬ d.forceIn f.star := d.free_not_forced f none
  rw [f.col _ hn]
  simp [fullColSq, columnSign, colGap, reducedGap, gap, f.isStar]

end Fourier.SignedWindow.Data
