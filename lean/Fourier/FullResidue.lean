import Fourier.CoherentResidue

/-!
# A single residue table for all minors

Factor the full finite products into selected and spectator coordinates.
The spectator factors are the products on the complementary subsets, with
the reciprocal derivative's minus sign on finite columns. A matched row
and column have reciprocal reduced products. Thus a single table on the
full alphabet supplies every minor used in the coherent window.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Classical Matrix

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {k : ℕ} (d : Data α β)

def rowGap (b b' : β) : ℝ := if b = b' then 1 else d.q b - d.q b'

def colGap (a a' : α) : ℝ :=
  if a = a' then 1 else
  match d.p a, d.p a' with
  | some x, some y => y - x
  | _, _ => 1

def columnSign (a : α) : ℝ := if d.p a = none then 1 else -1

def fullRowSq (b : β) : ℝ :=
  (∏ a, reducedGap (d.q b) (d.p a)) / ∏ b', d.rowGap b b'

def fullColSq (a : α) : ℝ :=
  d.columnSign a * (∏ b, reducedGap (d.q b) (d.p a)) / ∏ a', d.colGap a a'

def rowSpectator (Q : d.Out k) (P : d.In k) (i : Fin k) : ℝ :=
  (∏ a ∈ P.val.valᶜ, reducedGap (d.q (word Q.val i)) (d.p a)) /
    ∏ b ∈ Q.val.valᶜ, d.rowGap (word Q.val i) b

def colSpectator (Q : d.Out k) (P : d.In k) (j : Fin k) : ℝ :=
  d.columnSign (word P.val j) *
    (∏ b ∈ Q.val.valᶜ, reducedGap (d.q b) (d.p (word P.val j))) /
    ∏ a ∈ P.val.valᶜ, d.colGap (word P.val j) a

private theorem split_full {ι : Type} [LinearOrder ι] [Fintype ι] (B : Basis ι k) (f : ι → ℝ) :
    (∏ x, f x) = (∏ i, f (word B i)) * ∏ x ∈ B.valᶜ, f x := by
  rw [← Finset.prod_mul_prod_compl B.val f, ← Finset.prod_finset_coe f B.val]
  congr 1
  exact (Equiv.prod_comp (B.val.orderIsoOfFin B.property).toEquiv (fun x => f x.val)).symm

theorem row_sublist (Q : d.Out k) (P : d.In k) (i : Fin k) :
    unshiftedRowSq (d.rows Q) (d.cols P) (d.rowSpectator Q P) i =
      d.fullRowSq (word Q.val i) := by
  have eq (j) : rowDiff (d.rows Q) i j = d.rowGap (word Q.val i) (word Q.val j) := by
    have hinj : Function.Injective (word Q.val) := (Q.val.val.orderEmbOfFin Q.val.property).injective
    simp [rowDiff, rowGap, rows, hinj.eq_iff]
  rw [fullRowSq, split_full P.val, split_full Q.val]
  simp only [unshiftedRowSq, eq]
  simp only [rowSpectator, rows, cols, Function.comp_apply,
    div_eq_mul_inv, mul_inv]
  ring

theorem col_sublist (Q : d.Out k) (P : d.In k) (j : Fin k) :
    unshiftedColSq (d.rows Q) (d.cols P) (d.colSpectator Q P) j =
      d.fullColSq (word P.val j) := by
  have eq (i) : colDiff (d.cols P) j i = d.colGap (word P.val j) (word P.val i) := by
    have hinj : Function.Injective (word P.val) := (P.val.val.orderEmbOfFin P.val.property).injective
    simp [colDiff, colGap, cols, hinj.eq_iff]
    rfl
  rw [fullColSq, split_full Q.val, split_full P.val]
  simp only [unshiftedColSq, eq]
  simp only [colSpectator, rows, cols, Function.comp_apply,
    div_eq_mul_inv, mul_inv]
  ring

omit [Fintype α] [Fintype β] [LinearOrder α] in
theorem rowGap_ne (iq : Function.Injective d.q) (b b' : β) : d.rowGap b b' ≠ 0 := by
  unfold rowGap
  split
  · exact one_ne_zero
  · exact sub_ne_zero.mpr (iq.ne (by assumption))

omit [Fintype α] [Fintype β] [LinearOrder β] in
theorem colGap_ne (ip : Function.Injective d.p) (a a' : α) : d.colGap a a' ≠ 0 := by
  unfold colGap
  split
  · exact one_ne_zero
  · rename_i hn
    cases ha : d.p a with
    | none => exact one_ne_zero
    | some x =>
      cases hb : d.p a' with
      | none => exact one_ne_zero
      | some y => exact sub_ne_zero.mpr fun he => hn (ip (by rw [ha, hb, he]))

omit [Fintype α] [LinearOrder α] in
private theorem matched_col_num (iq : Function.Injective d.q) (a : α) (b : β)
    (hm : d.p a = some (d.q b)) :
    (∏ k, reducedGap (d.q k) (d.p a)) =
      (-1 : ℝ) ^ Fintype.card β * (-1) * ∏ k, d.rowGap b k := by
  have aux (k : β) : reducedGap (d.q k) (d.p a) =
      (-1 : ℝ) * (if k = b then -1 else 1) * d.rowGap b k := by
    by_cases hk : k = b
    · simp [hk, hm, rowGap, reducedGap]
    · simp [hm, rowGap, reducedGap, hk, Ne.symm hk, iq.eq_iff, gap]
  simp only [aux, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ]
  simp

omit [Fintype β] [LinearOrder β] in
private theorem matched_row_num (ip : Function.Injective d.p) (a star : α) (b : β)
    (hm : d.p a = some (d.q b)) (hs : d.p star = none) :
    (∏ k, reducedGap (d.q b) (d.p k)) =
      (-1 : ℝ) ^ Fintype.card α * ∏ k, d.colGap a k := by
  have hne : a ≠ star := by rintro rfl; rw [hs] at hm; contradiction
  have aux (k : α) : reducedGap (d.q b) (d.p k) =
      (-1 : ℝ) * (if k = a then -1 else 1) * (if k = star then -1 else 1) * d.colGap a k := by
    by_cases hk : k = a
    · simp [hk, hm, hne, colGap, reducedGap]
    by_cases ht : k = star
    · simp [ht, hs, hm, hne, hne.symm, colGap, reducedGap, gap]
    have mn : d.p k ≠ some (d.q b) := fun e => hk (ip (e.trans hm.symm))
    have sn : d.p k ≠ none := fun e => ht (ip (e.trans hs.symm))
    simp only [reducedGap, if_neg mn, colGap, if_neg hk, if_neg ht, if_neg (Ne.symm hk), hm]
    cases he : d.p k with
    | none => contradiction
    | some y => simp [gap]
  simp only [aux, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ]
  simp

/-- The reduced products on a matching pair are reciprocal. Both the
star and the sign of the reciprocal derivative enter the cancellation. -/
theorem matched_reciprocal (iq : Function.Injective d.q) (ip : Function.Injective d.p)
    (card : Fintype.card α = Fintype.card β) (star : α) (hs : d.p star = none)
    (a : α) (b : β) (hm : d.p a = some (d.q b)) :
    d.fullRowSq b * d.fullColSq a = 1 := by
  have hr : (∏ k, d.rowGap b k) ≠ 0 := Finset.prod_ne_zero_iff.mpr fun k _ => d.rowGap_ne iq b k
  have hc : (∏ k, d.colGap a k) ≠ 0 := Finset.prod_ne_zero_iff.mpr fun k _ => d.colGap_ne ip a k
  rw [fullRowSq, fullColSq, d.matched_col_num iq a b hm, d.matched_row_num ip a star b hm hs, card]
  have hs' : d.columnSign a = -1 := by simp [columnSign, hm]
  rw [hs']
  have hn : ((-1 : ℝ) ^ Fintype.card β) ^ 2 = 1 := by
    rw [← pow_mul, Nat.mul_comm, pow_mul]
    simp
  field_simp
  all_goals exact hn

/-- These hypotheses concern only the single full one-particle table.
There is no condition on the weights supplied at forced labels. -/
structure FullResidues where
  card : Fintype.card α = Fintype.card β
  star : α
  isStar : d.p star = none
  rowPos : ∀ b, 0 < d.fullRowSq b
  colPos : ∀ a, 0 < d.fullColSq a
  row : ∀ b, ¬ d.forceOut b → d.row b = Real.sqrt (d.fullRowSq b)
  col : ∀ a, ¬ d.forceIn a → d.col a = Real.sqrt (d.fullColSq a)

/-- Matched labels use their reduced row normalization, extended
arbitrarily off the content list. -/
def residueScale (x : ℝ) : ℝ :=
  if h : ∃ b, d.q b = x then Real.sqrt (d.fullRowSq h.choose) else 1

omit [LinearOrder α] in
theorem residueScale_at (iq : Function.Injective d.q) (b : β) :
    d.residueScale (d.q b) = Real.sqrt (d.fullRowSq b) := by
  have he : ∃ b', d.q b' = d.q b := ⟨b, rfl⟩
  rw [residueScale, dif_pos he, iq he.choose_spec]

theorem residueScale_ne (f : d.FullResidues) (x : ℝ) : d.residueScale x ≠ 0 := by
  unfold residueScale
  split
  · exact (Real.sqrt_pos_of_pos (f.rowPos _)).ne'
  · exact one_ne_zero

private theorem in_basis {ι : Type} [LinearOrder ι] (B : Basis ι k)
    {x : ι} (hx : x ∈ B.val) : ∃ i, word B i = x := by
  obtain ⟨i, hi⟩ := (B.val.orderIsoOfFin B.property).surjective ⟨x, hx⟩
  exact ⟨i, congrArg Subtype.val hi⟩

theorem selected_residues (g : d.IntegerBoundary) (f : d.FullResidues)
    (Q : d.Out k) (P : d.In k) :
    ResidueData (d.rows Q) (d.cols P) (d.row ∘ word Q.val) (d.col ∘ word P.val)
      (d.rowSpectator Q P) (d.colSpectator Q P) d.residueScale := by
  refine ⟨d.residueScale_ne f, ?_, ?_, ?_, ?_⟩
  · intro i
    rw [d.row_sublist, splitRow]
    split
    · exact d.residueScale_at g.injective _
    · rename_i hn
      apply f.row
      rintro ⟨a, ha⟩
      obtain ⟨j, hj⟩ := in_basis P.val (P.property a ⟨word Q.val i, ha⟩)
      exact hn ⟨j, by simp [rows, cols, hj, ha]⟩
  · intro j
    rw [d.col_sublist, splitCol]
    split
    · rename_i hc
      obtain ⟨i, hi⟩ := hc
      change d.p (word P.val j) = some (d.q (word Q.val i)) at hi
      have hr := d.matched_reciprocal g.injective g.inputDistinct f.card f.star f.isStar _ _ hi
      have inv : d.fullColSq (word P.val j) = (d.fullRowSq (word Q.val i))⁻¹ :=
        eq_inv_of_mul_eq_one_left (by rw [mul_comm]; exact hr)
      simp only [cols, Function.comp_apply, hi, Option.getD_some, d.residueScale_at g.injective,
        inv, Real.sqrt_inv]
    · rename_i hn
      apply f.col
      rintro ⟨b, hb⟩
      obtain ⟨i, hi⟩ := in_basis Q.val (Q.property b ⟨word P.val j, hb⟩)
      exact hn ⟨i, by simp [rows, cols, hi, hb]⟩
  · intro i
    rw [d.row_sublist]
    exact (f.rowPos _).le
  · intro j
    rw [d.col_sublist]
    exact (f.colPos _).le

def fullSpectators (k : ℕ) (g : d.IntegerBoundary) (f : d.FullResidues) : d.Spectators k where
  row := d.rowSpectator
  col := d.colSpectator
  scale := d.residueScale
  data := d.selected_residues g f

variable {d} {Ω : Type} (L : d.Alphabet k Ω)

/-- All selected lists are derived from one ambient table. -/
theorem full_residue_stream (g : d.IntegerBoundary) (f : d.FullResidues) :
    residueStream L (d.fullSpectators k g f) =
      signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
        Subtype.val Subtype.val :=
  residueStream_eq L g (d.fullSpectators k g f)

end Fourier.SignedWindow.Data
