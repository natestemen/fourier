import Fourier.WindowUnitary

/-!
# A local crossing before deleting temporary lower ties

Between two successive letters an input can meet the row below it.
Its reduced residue may be negative. Only free rows and columns need
positive residues. Keep every pair as a unit wire so a step acts on
fixed registers even when the number of free coordinates changes.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Triangular
open scoped Classical Matrix

variable {α β : Type} {d : Data α β}

/-- Upper and lower coincidences are both allowed. The star is
paired to the bottom row. -/
structure Weak (d : Data α β) extends d.DistinctNodes where
  star : α
  isStar : d.p star = none
  pair : α ≃ β
  upper : ∀ a y, d.p a = some y → y ≤ d.q (pair a)
  below : ∀ a i y, d.p a = some y → d.p i < some y → d.q (pair i) ≤ y

namespace Weak

variable (u : Weak d) [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]

omit [LinearOrder α] [Fintype α] [Fintype β] in
private theorem row_ratio (b : β) (hb : ¬ d.forceOut b) (a : α) :
    0 < reducedGap (d.q b) (d.p a) / d.rowGap b (u.pair a) := by
  have hn : d.p a ≠ some (d.q b) := fun h => hb ⟨a,h⟩
  rw [reducedGap, if_neg hn]
  obtain ⟨j,rfl⟩ := u.pair.surjective b
  by_cases e : j = a
  · subst j
    simp only [rowGap, if_true, div_one]
    cases ha : d.p a with
    | none => exact zero_lt_one
    | some x =>
      exact sub_pos.mpr (lt_of_le_of_ne (u.upper a x ha) (fun h => hn (ha.trans (congrArg some h))))
  rw [rowGap, if_neg (u.pair.injective.ne e)]
  have comp : d.p j < d.p a ∨ d.p a < d.p j := by
    have ne := u.inputDistinct.ne e
    cases hj : d.p j <;> cases ha : d.p a <;> simp [hj,ha] at ne ⊢
    exact ne
  rcases comp with h|h
  · cases ha : d.p a with
    | none => rw [ha] at h; simp at h
    | some x =>
      have hlt : d.q (u.pair j) < x :=
        lt_of_le_of_ne (u.below a j x ha (ha ▸ h)) (fun he => hn (ha.trans (congrArg some he.symm)))
      exact div_pos_of_neg_of_neg (sub_neg.mpr hlt) (sub_neg.mpr (hlt.trans_le (u.upper a x ha)))
  · cases hj : d.p j with
    | none => rw [hj] at h; simp at h
    | some y =>
      have hg := u.upper j y hj
      have hl := u.below j a y hj (hj ▸ h)
      apply div_pos _ (sub_pos.mpr (lt_of_le_of_ne (hl.trans hg)
        (u.injective.ne (u.pair.injective.ne (Ne.symm e)))))
      cases ha : d.p a with
      | none => exact zero_lt_one
      | some x =>
        have lt : x < y := by simpa [ha,hj] using h
        exact sub_pos.mpr (lt.trans_le hg)

include u in
omit [LinearOrder α] in
theorem row_pos (b : β) (hb : ¬ d.forceOut b) : 0 < d.fullRowSq b := by
  rw [fullRowSq, ← Equiv.prod_comp u.pair (d.rowGap b), ← Finset.prod_div_distrib]
  exact Finset.prod_pos fun a _ => u.row_ratio b hb a

omit [LinearOrder β] [Fintype α] [Fintype β] in
private theorem col_ratio (a i : α) (free : ¬ d.forceIn a) (y : ℝ) (ha : d.p a = some y) :
    0 < (if i = u.star then (-1 : ℝ) else 1) *
      reducedGap (d.q (u.pair i)) (d.p a) / d.colGap a i := by
  cases hi : d.p i with
  | none =>
    have he := u.inputDistinct (hi.trans u.isStar.symm)
    have han : a ≠ i := fun e => by rw [e, hi] at ha; contradiction
    have hlt : d.q (u.pair i) < y := by
      exact lt_of_le_of_ne (u.below a i y ha (by simp [hi]))
        (fun e => free ⟨_,ha.trans (congrArg some e.symm)⟩)
    rw [if_pos he, ha, reducedGap, if_neg (fun e => hlt.ne.symm (Option.some.inj e)), gap]
    simp only [colGap, if_neg han, ha, hi, div_one, neg_one_mul]
    exact neg_pos.mpr (sub_neg.mpr hlt)
  | some x =>
    have hn : i ≠ u.star := fun e => by rw [e, u.isStar] at hi; contradiction
    rw [if_neg hn, one_mul, ha]
    rcases lt_trichotomy x y with hxy | hxy | hxy
    · have hlt : d.q (u.pair i) < y := lt_of_le_of_ne (u.below a i y ha (by simp [hi,hxy]))
        (fun e => free ⟨_,ha.trans (congrArg some e.symm)⟩)
      have hne : a ≠ i := fun e => hxy.ne (Option.some.inj (hi.symm.trans (e ▸ ha)))
      rw [reducedGap, if_neg (fun e => hlt.ne.symm (Option.some.inj e)), gap,
        colGap, if_neg hne, hi, ha]
      exact div_pos_of_neg_of_neg (sub_neg.mpr hlt) (sub_neg.mpr hxy)
    · have he := u.inputDistinct (hi.trans ((congrArg some hxy).trans ha.symm))
      rw [he, colGap, if_pos rfl, div_one]
      unfold reducedGap
      split
      · exact zero_lt_one
      · rename_i heq
        exact sub_pos.mpr (lt_of_le_of_ne (u.upper a y ha) fun e => heq (congrArg some e))
    · have hlt := hxy.trans_le (u.upper i x hi)
      have hne : a ≠ i := fun e => hxy.ne (Option.some.inj (ha.symm.trans (e.symm ▸ hi)))
      rw [reducedGap, if_neg (fun e => hlt.ne (Option.some.inj e)), gap,
        colGap, if_neg hne, hi, ha]
      exact div_pos (sub_pos.mpr hlt) (sub_pos.mpr hxy)

include u in
omit [LinearOrder β] in
theorem col_pos (a : α) (free : ¬ d.forceIn a) : 0 < d.fullColSq a := by
  cases ha : d.p a with
  | none =>
    have hg (i : α) : d.colGap a i = 1 := by simp [colGap, ha]
    simp [fullColSq, columnSign, ha, hg, reducedGap, gap]
  | some y =>
    have sign : d.columnSign a = ∏ i, if i = u.star then (-1 : ℝ) else 1 := by
      simp [columnSign, ha]
    rw [fullColSq, sign, ← Equiv.prod_comp u.pair (fun b => reducedGap (d.q b) (d.p a)),
      ← Finset.prod_mul_distrib, ← Finset.prod_div_distrib]
    exact Finset.prod_pos fun i _ => u.col_ratio a i free y ha

def weights : d.normalized.FreeWeights where
  card := Fintype.card_congr u.pair
  star := u.star
  isStar := u.isStar
  rowPos := u.row_pos
  colPos := u.col_pos
  row _ _ := rfl
  col _ _ := rfl

include u in
theorem columns : d.normalized.particleᴴ * d.normalized.particle = 1 :=
  d.normalized.particle_columns_free ⟨u.injective, u.inputDistinct⟩ u.weights

end Weak
end Fourier.SignedWindow.Data
