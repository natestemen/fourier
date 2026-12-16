import Fourier.FullResidue

/-!
# Integer interlacing supplies the full signed-window data

Pair the star with the bottom row and each finite input with the row
immediately above it. The lower inequalities are strict after deleting
permanently blocked labels. The upper inequalities allow forced matches.
This arrangement proves the signs of both residue products and guarantees
that every lower input in a unit-spaced pair has a matching output.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Classical Matrix

variable {α β : Type} {d : Data α β}

/-- A coordinate description of the ambient interlacing lists after
blocked pairs have been deleted. No order on the labels is required. -/
structure Interlaced (d : Data α β) where
  star : α
  isStar : d.p star = none
  upperRow : α ≃ β
  z : β → ℤ
  output : ∀ b, d.q b = (z b : ℝ)
  distinct : Function.Injective z
  input : ∀ a y, d.p a = some y → ∃ w : ℤ, y = w
  inputDistinct : Function.Injective d.p
  upper : ∀ a y, d.p a = some y → y ≤ d.q (upperRow a)
  lower : ∀ a i y x, d.p a = some y → d.p i = some x → y < x → d.q (upperRow a) < x
  bottom : ∀ a y, d.p a = some y → d.q (upperRow star) < y

namespace Interlaced
variable (u : Interlaced d)

def boundary : d.IntegerBoundary where
  z := u.z
  distinct := u.distinct
  output := u.output
  input := u.input
  inputDistinct := u.inputDistinct
  lower := by
    intro a a' y ha ha'
    have ge := u.upper a y ha
    have lt := u.lower a a' y (y+1) ha ha' (lt_add_one y)
    obtain ⟨w, hw⟩ := u.input a y ha
    refine ⟨u.upperRow a, ?_⟩
    rw [u.output, hw] at ge lt ⊢
    have ge' : w ≤ u.z (u.upperRow a) := by exact_mod_cast ge
    have lt' : u.z (u.upperRow a) < w + 1 := by exact_mod_cast lt
    exact congrArg Int.cast (show u.z (u.upperRow a) = w by omega)

private theorem row_below (b : β) (a : α) (y : ℝ) (ha : d.p a = some y) :
    d.q b < y ↔ d.q b < d.q (u.upperRow a) := by
  constructor
  · exact fun h => h.trans_le (u.upper a y ha)
  · intro h
    obtain ⟨i, rfl⟩ := u.upperRow.surjective b
    cases hi : d.p i with
    | none =>
      have he := u.inputDistinct (hi.trans u.isStar.symm)
      rw [he]
      exact u.bottom a y ha
    | some x =>
      rcases lt_trichotomy x y with hxy | hxy | hxy
      · exact u.lower i a x y hi ha hxy
      · have he := u.inputDistinct (hi.trans ((congrArg some hxy).trans ha.symm))
        exact (h.ne (by rw [he])).elim
      · exact (h.asymm ((u.lower a i y x ha hi hxy).trans_le (u.upper i x hi))).elim

private theorem bottom_le (b : β) : d.q (u.upperRow u.star) ≤ d.q b := by
  obtain ⟨i, rfl⟩ := u.upperRow.surjective b
  cases hi : d.p i with
  | none => rw [u.inputDistinct (hi.trans u.isStar.symm)]
  | some y => exact ((u.bottom i y hi).trans_le (u.upper i y hi)).le

variable [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]

omit [LinearOrder α] [Fintype α] [Fintype β] in
private theorem row_ratio (b : β) (a : α) :
    0 < reducedGap (d.q b) (d.p a) / d.rowGap b (u.upperRow a) := by
  have eq : Function.Injective d.q := u.boundary.injective
  cases ha : d.p a with
  | none =>
    have he := u.inputDistinct (ha.trans u.isStar.symm)
    rw [he]
    apply div_pos
    · simp [reducedGap, gap]
    unfold rowGap
    split
    · exact zero_lt_one
    · exact sub_pos.mpr (lt_of_le_of_ne (u.bottom_le b) (eq.ne (Ne.symm (by assumption))))
  | some y =>
    by_cases h : d.q b < y
    · have h' := (u.row_below b a y ha).mp h
      have ne : b ≠ u.upperRow a := fun e => h'.ne (congrArg d.q e)
      rw [reducedGap, if_neg (fun e => h.ne.symm (Option.some.inj e)), gap, rowGap, if_neg ne]
      exact div_pos_of_neg_of_neg (sub_neg.mpr h) (sub_neg.mpr h')
    · have h' : d.q (u.upperRow a) ≤ d.q b := le_of_not_gt
        (fun lt => h ((u.row_below b a y ha).mpr lt))
      apply div_pos
      · unfold reducedGap
        split
        · exact zero_lt_one
        · rename_i hn
          exact sub_pos.mpr (lt_of_le_of_ne (le_of_not_gt h) fun e => hn (congrArg some e))
      unfold rowGap
      split
      · exact zero_lt_one
      · exact sub_pos.mpr (lt_of_le_of_ne h' (eq.ne (Ne.symm (by assumption))))

include u in
omit [LinearOrder α] in
theorem row_pos (b : β) : 0 < d.fullRowSq b := by
  rw [fullRowSq, ← Equiv.prod_comp u.upperRow (d.rowGap b), ← Finset.prod_div_distrib]
  exact Finset.prod_pos fun a _ => u.row_ratio b a

omit [LinearOrder β] [Fintype α] [Fintype β] in
private theorem col_ratio (a i : α) (y : ℝ) (ha : d.p a = some y) :
    0 < (if i = u.star then (-1 : ℝ) else 1) *
      reducedGap (d.q (u.upperRow i)) (d.p a) / d.colGap a i := by
  cases hi : d.p i with
  | none =>
    have he := u.inputDistinct (hi.trans u.isStar.symm)
    have han : a ≠ i := fun e => by rw [e, hi] at ha; contradiction
    have hlt : d.q (u.upperRow i) < y := by rw [he]; exact u.bottom a y ha
    rw [if_pos he, ha, reducedGap, if_neg (fun e => hlt.ne.symm (Option.some.inj e)), gap]
    simp only [colGap, if_neg han, ha, hi, div_one, neg_one_mul]
    exact neg_pos.mpr (sub_neg.mpr hlt)
  | some x =>
    have hn : i ≠ u.star := fun e => by rw [e, u.isStar] at hi; contradiction
    rw [if_neg hn, one_mul, ha]
    rcases lt_trichotomy x y with hxy | hxy | hxy
    · have hlt := u.lower i a x y hi ha hxy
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
theorem col_pos (a : α) : 0 < d.fullColSq a := by
  cases ha : d.p a with
  | none =>
    have hg (i : α) : d.colGap a i = 1 := by simp [colGap, ha]
    simp [fullColSq, columnSign, ha, hg, reducedGap, gap]
  | some y =>
    have sign : d.columnSign a = ∏ i, if i = u.star then (-1 : ℝ) else 1 := by
      simp [columnSign, ha]
    rw [fullColSq, sign, ← Equiv.prod_comp u.upperRow (fun b => reducedGap (d.q b) (d.p a)),
      ← Finset.prod_mul_distrib, ← Finset.prod_div_distrib]
    exact Finset.prod_pos fun i _ => u.col_ratio a i y ha

/-- Only the formulas at free labels must be supplied for a table whose
coordinates are interlaced. Positivity and all forced products follow. -/
def residues (row : ∀ b, ¬ d.forceOut b → d.row b = Real.sqrt (d.fullRowSq b))
    (col : ∀ a, ¬ d.forceIn a → d.col a = Real.sqrt (d.fullColSq a)) : d.FullResidues where
  card := Fintype.card_congr u.upperRow
  star := u.star
  isStar := u.isStar
  rowPos := u.row_pos
  colPos := u.col_pos
  row := row
  col := col

variable {k : ℕ} {Ω : Type} (L : d.Alphabet k Ω)

/-- Interlacing and the two free-node formulas suffice for the coherent
identity on every selected minor. -/
theorem coherent (row : ∀ b, ¬ d.forceOut b → d.row b = Real.sqrt (d.fullRowSq b))
    (col : ∀ a, ¬ d.forceIn a → d.col a = Real.sqrt (d.fullColSq a)) :
    residueStream L (d.fullSpectators k u.boundary (u.residues row col)) =
      signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
        Subtype.val Subtype.val :=
  full_residue_stream L u.boundary (u.residues row col)

end Interlaced

variable [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]

/-- Build the one-particle table from its coordinate lists. The displayed
weights on coincident coordinates are immaterial to the wired matrix. -/
def normalized (d : Data α β) : Data α β :=
  ⟨d.q, d.p, fun b => Real.sqrt (d.fullRowSq b), fun a => Real.sqrt (d.fullColSq a)⟩

namespace Interlaced

def normalizedBoundary (u : Interlaced d) : Interlaced d.normalized where
  star := u.star
  isStar := u.isStar
  upperRow := u.upperRow
  z := u.z
  output := u.output
  distinct := u.distinct
  input := u.input
  inputDistinct := u.inputDistinct
  upper := u.upper
  lower := u.lower
  bottom := u.bottom

/-- The selected residue factors are determined by the ambient coordinates. -/
def spectators (u : Interlaced d) (k : ℕ) : d.normalized.Spectators k :=
  d.normalized.fullSpectators k u.normalizedBoundary.boundary
    (u.normalizedBoundary.residues (fun _ _ => rfl) (fun _ _ => rfl))

/-- The coordinate-only version, with no supplied residue identities,
positivity hypotheses, or stream isometry assumption. -/
theorem normalized_coherent (u : Interlaced d) {k : ℕ} {Ω : Type}
    (L : d.normalized.Alphabet k Ω) :
    residueStream L (u.spectators k) =
      signed L * ((wedge β k)ᴴ * tensor k d.normalized.particle * wedge α k).submatrix
        Subtype.val Subtype.val :=
  u.normalizedBoundary.coherent L (fun _ _ => rfl) (fun _ _ => rfl)

end Interlaced
end Fourier.SignedWindow.Data
