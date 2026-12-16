import Fourier.WindowLimit

/-!
# Local products for surviving signed paths

At a forced match split the common normalization between the row and
the column using an arbitrary positive scale and its reciprocal. At an
ordinary pair use the unshifted row and column weights. Each mixed shift
contributes one square root to its earlier output row and one to its later
input column. This gives local factors without singular denominators. A
same-time forced entry is exactly +1. The source coefficient cancels the
old-only factors, including when a star is present.
-/

noncomputable section
namespace Fourier.Triangular
open Equiv
open scoped Classical

variable {h : ℕ} (q : Fin h → ℝ) (p : Fin h → Option ℝ)
  (α β : Fin h → ℝ) (σ : Perm (Fin h))

/-- Leave a coincident denominator out of a path product. -/
def safeBare (x : ℝ) (y : Option ℝ) : ℝ := if y = some x then 1 else bare x y

/-- For a prior forced output the mixed numerator at its matching input is one. -/
def safeMixed (a b : Fin h) : ℝ :=
  if p (σ b) = some (q a) then 1 else mixed q p a b (σ b)

theorem column_admissible (ok : Admissible q p σ) (b : Fin h) :
    columnScale q p (σ b) * polynomialStage q p Finset.univ b (σ b) =
      safeBare (q b) (p (σ b)) * ∏ a, safeMixed q p σ a b := by
  have diag : (∏ a, if a = b then safeBare (q b) (p (σ b)) else 1) =
      safeBare (q b) (p (σ b)) := by simp
  simp only [columnScale, polynomialStage, Matrix.of_apply, ← Finset.prod_mul_distrib]
  rw [← diag, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun a _ => ?_
  rcases lt_trichotomy a b with hab | rfl | hba
  · by_cases hm : p (σ b) = some (q a)
    · simp [piece, hab.ne, hab, safeMixed, hm, raised]
    · simp [piece, hab.ne, hab, safeMixed, mixed, hm, bare_mul_raised hm]
  · simp [piece, safeMixed, safeBare, mixed]
  · have hn := ok.1 a b hba
    simp [piece, hba.ne.symm, not_lt.mpr hba.le, safeMixed, mixed, hn, bare_mul_gap hn]

/-- The old-letter pair factors omit every comparison involving a star. -/
def oldFactor (a b : Fin h) : ℝ :=
  if a < b then
    match p (σ a), p (σ b) with
    | some x, some y => 1 - (y-x)⁻¹
    | _, _ => 1
  else 1

def oldRoot : ℝ := ∏ a, ∏ b, Real.sqrt (oldFactor p σ a b)

/-- Star-last sign and factorial normalization, with no content factor
for a star. -/
def source : ℝ := ((Perm.sign σ : ℤ) : ℝ) * (oldRoot p σ / Real.sqrt (h.factorial : ℝ))

/-- Arbitrary nonvanishing factors split between paired forced nodes.
The actual residue factors are one possible choice. -/
def splitRow (t : ℝ → ℝ) (i : Fin h) : ℝ :=
  if forcedRow q p i then t (q i) else α i

def splitCol (t : ℝ → ℝ) (j : Fin h) : ℝ :=
  if forcedCol q p j then (t ((p j).getD 0))⁻¹ else β j

def baseEntry (t : ℝ → ℝ) (i : Fin h) : ℝ :=
  splitRow q p α t i * splitCol q p β t (σ i) * safeBare (q i) (p (σ i))

/-- Local update ratios contributed by prior outputs and future inputs. -/
def localRow (i : Fin h) : ℝ :=
  (∏ a, (Real.sqrt (factor q a i))⁻¹) * ∏ b, Real.sqrt (safeMixed q p σ i b)

def localCol (i : Fin h) : ℝ :=
  (∏ a, Real.sqrt (safeMixed q p σ a i)) * ∏ b, (Real.sqrt (oldFactor p σ i b))⁻¹

def localEntry (t : ℝ → ℝ) (i : Fin h) : ℝ :=
  baseEntry q p α β σ t i * localRow q p σ i * localCol q p σ i

private theorem split_product (iq : Function.Injective q) (ip : Function.Injective p)
    (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0) :
    (∏ i, splitRow q p α t i) * (∏ j, splitCol q p β t j) =
      (∏ i, rowWeight q p α i) * ∏ j, if forcedCol q p j then 1 else β j := by
  obtain ⟨ρ, hp⟩ := exists_pairing q p iq ip
  rw [← Equiv.prod_comp ρ (splitCol q p β t),
    ← Equiv.prod_comp ρ (fun j => if forcedCol q p j then 1 else β j),
    ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  by_cases hm : p (ρ i) = some (q i)
  · have hr : forcedRow q p i := ⟨ρ i, hm⟩
    have hc : forcedCol q p (ρ i) := ⟨i, hm⟩
    simp only [splitRow, splitCol, rowWeight, if_pos hr, if_pos hc, hm, Option.getD_some,
      mul_inv_cancel₀ (ht _), one_mul]
  · have hr : ¬ forcedRow q p i := by
      rintro ⟨j, hj⟩
      exact hm (by rw [hp i j hj, hj])
    have hc : ¬ forcedCol q p (ρ i) := by
      rintro ⟨a, ha⟩
      have hi := ρ.injective (hp a (ρ i) ha)
      exact hm (by rwa [hi] at ha)
    simp [splitRow, splitCol, rowWeight, hr, hc]

private theorem product_base (iq : Function.Injective q) (ip : Function.Injective p)
    (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0) (ok : Admissible q p σ) :
    (∏ i, scaled q p α β Finset.univ i (σ i)) =
      (∏ i, baseEntry q p α β σ t i) * ∏ b, ∏ a, safeMixed q p σ a b := by
  have term (i : Fin h) : scaled q p α β Finset.univ i (σ i) =
      rowWeight q p α i * (if forcedCol q p (σ i) then 1 else β (σ i)) *
        safeBare (q i) (p (σ i)) * ∏ a, safeMixed q p σ a i := by
    simp only [scaled, Matrix.of_apply, colWeight, mul_assoc, column_admissible q p σ ok i]
  simp only [term, baseEntry, Finset.prod_mul_distrib,
    Equiv.prod_comp σ (splitCol q p β t), split_product q p α β iq ip t ht,
    Equiv.prod_comp σ (fun j => if forcedCol q p j then 1 else β j)]

private theorem product_local (t : ℝ → ℝ) (hm : ∀ a b, 0 ≤ safeMixed q p σ a b) :
    (∏ i, localEntry q p α β σ t i) =
      ((∏ i, baseEntry q p α β σ t i) * ∏ b, ∏ a, safeMixed q p σ a b) *
        (root q)⁻¹ * (oldRoot p σ)⁻¹ := by
  have hor : (∏ i, ∏ a, Real.sqrt (factor q a i)) = root q := Finset.prod_comm
  have mix : (∏ i, ∏ b, Real.sqrt (safeMixed q p σ i b)) =
      ∏ b, ∏ i, Real.sqrt (safeMixed q p σ i b) := Finset.prod_comm
  have sqprod : (∏ b, ∏ a, Real.sqrt (safeMixed q p σ a b)) ^ 2 =
      ∏ b, ∏ a, safeMixed q p σ a b := by
    simp only [← Finset.prod_pow, Real.sq_sqrt (hm _ _)]
  simp only [localEntry, localRow, localCol, Finset.prod_mul_distrib, Finset.prod_inv_distrib,
    hor, mix, oldRoot]
  rw [← sqprod]
  ring

/-- A surviving path weight is exactly its signed input coefficient times
the product of local entries. There is no limit or matrix determinant
in the local formula. -/
theorem source_mul_local (iq : Function.Injective q) (ip : Function.Injective p)
    (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0) (ok : Admissible q p σ)
    (hm : ∀ a b, 0 ≤ safeMixed q p σ a b) (ho : oldRoot p σ ≠ 0) :
    source p σ * (∏ i, localEntry q p α β σ t i) = clearedW q p α β σ := by
  rw [source, product_local q p α β σ t hm, ← product_base q p α β σ iq ip t ht ok, clearedW]
  field_simp

/-- At a same-time forced pair the mixed factors cancel the two
within-word updates. This is the +1 detour, independent of the splitting
scale and of all other weights. -/
theorem local_detour (iq : Function.Injective q) (ip : Function.Injective p)
    (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0) (i : Fin h) (hi : p (σ i) = some (q i))
    (l : Legal q) (ho : ∀ a b, 0 < oldFactor p σ a b) :
    localEntry q p α β σ t i = 1 := by
  have hr : forcedRow q p i := ⟨σ i, hi⟩
  have hc : forcedCol q p (σ i) := ⟨i, hi⟩
  have base : baseEntry q p α β σ t i = 1 := by
    simp only [baseEntry, splitRow, splitCol, safeBare, if_pos hr, if_pos hc, hi, if_true,
      Option.getD_some, mul_inv_cancel₀ (ht _), mul_one]
  have prev (a : Fin h) : safeMixed q p σ a i = factor q a i := by
    by_cases haz : a < i
    · have hn : p (σ i) ≠ some (q a) := by
        rw [hi]
        exact fun e => (iq.ne haz.ne.symm) (Option.some.inj e)
      rw [safeMixed, if_neg hn]
      simp only [factor, mixed, if_pos haz, hi, shift,
        ← neg_sub (q i) (q a), inv_neg, sub_eq_add_neg]
    · simp [safeMixed, mixed, factor, haz]
  have next (b : Fin h) : safeMixed q p σ i b = oldFactor p σ i b := by
    by_cases hib : i < b
    · have hn : p (σ b) ≠ some (q i) := by
        rw [← hi]
        exact ip.ne (σ.injective.ne hib.ne.symm)
      simp only [safeMixed, if_neg hn, mixed, oldFactor, if_pos hib, hi]
      cases p (σ b) with
      | none => rfl
      | some y =>
        simp only [shift, ← neg_sub y (q i), inv_neg, sub_eq_add_neg]
    · simp [safeMixed, mixed, oldFactor, hib]
  have hp : (∏ a, Real.sqrt (factor q a i)) ≠ 0 :=
    (Finset.prod_pos fun a _ => Real.sqrt_pos_of_pos (factor_pos q l a i)).ne'
  have hn : (∏ b, Real.sqrt (oldFactor p σ i b)) ≠ 0 :=
    (Finset.prod_pos fun b _ => Real.sqrt_pos_of_pos (ho i b)).ne'
  simp only [localEntry, base, localRow, localCol, prev, next, Finset.prod_inv_distrib]
  field_simp

/-- The gap hypotheses required for a local decomposition. They hold in
particular for arbitrary integer lists, without strict interlacing. -/
structure Spacing : Prop where
  old : ∀ i j x y, p i = some x → p j = some y → x < y → 1 ≤ y - x
  cross : ∀ i j y, p j = some y → q i < y → 1 ≤ y - q i

theorem spacing_of_int (hq : ∀ i, ∃ z : ℤ, q i = z)
    (hp : ∀ j y, p j = some y → ∃ z : ℤ, y = z) : Spacing q p := by
  have aux (x y : ℤ) (hxy : (x : ℝ) < y) : (1 : ℝ) ≤ (y : ℝ) - x := by
    have hi : x < y := by exact_mod_cast hxy
    exact_mod_cast show (1 : ℤ) ≤ y - x by omega
  constructor
  · intro i j x y hx hy hxy
    obtain ⟨m, rfl⟩ := hp i x hx
    obtain ⟨n, rfl⟩ := hp j y hy
    exact aux _ _ hxy
  · intro i j y hy hxy
    obtain ⟨m, hm⟩ := hq i
    obtain ⟨n, rfl⟩ := hp j y hy
    rw [hm] at hxy ⊢
    exact aux _ _ hxy

private theorem positive_gap {x y : ℝ} (hne : x ≠ y)
    (space : x < y → 1 ≤ y - x) (ok : y ≠ x + 1) : 0 < 1 - (y - x)⁻¹ := by
  apply sub_pos.mpr
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · apply inv_lt_one_of_one_lt₀
    exact lt_of_le_of_ne (space hlt) (fun e => ok (by rw [add_comm, ← e.symm]; ring))
  · exact (inv_lt_zero.mpr (sub_neg.mpr hgt)).trans zero_lt_one

theorem oldFactor_pos (ip : Function.Injective p) (s : Spacing q p)
    (l : OldLegal p σ) (a b : Fin h) : 0 < oldFactor p σ a b := by
  unfold oldFactor
  split
  · rename_i hab
    cases ha : p (σ a) with
    | none => exact zero_lt_one
    | some x =>
      cases hb : p (σ b) with
      | none => exact zero_lt_one
      | some y =>
        apply positive_gap _ (s.old _ _ _ _ ha hb)
        · exact fun e => l a b x hab ha (by rw [hb, e])
        · exact fun e => hab.ne (σ.injective (ip (by rw [ha, hb, e])))
  · exact zero_lt_one

theorem safeMixed_pos (s : Spacing q p) (ok : Admissible q p σ) (a b : Fin h) :
    0 < safeMixed q p σ a b := by
  unfold safeMixed mixed
  split
  · exact zero_lt_one
  · rename_i hn
    split
    · rename_i hab
      cases hb : p (σ b) with
      | none => exact zero_lt_one
      | some y =>
        rw [shift, ← neg_sub y (q a), inv_neg, ← sub_eq_add_neg]
        exact positive_gap (fun e => hn (by rw [hb, e])) (s.cross a (σ b) y hb)
          (fun e => ok.2 a b hab (by rw [hb, e]))
    · exact zero_lt_one

/-- End-to-end local product sum in presented order, including forced detours
and a possible star. The only input-order premise is the lower-neighbor
condition on the selected lists. -/
theorem local_sum (iq : Function.Injective q) (ip : Function.Injective p)
    (l : Legal q) (s : Spacing q p) (hf : LowerForced q p)
    (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0) :
    (∑ σ with Admissible q p σ,
      source p σ * (∏ i, localEntry q p α β σ t i)) =
      root q / Real.sqrt (h.factorial : ℝ) * (wired q p α β).det := by
  rw [← sum_clearedW q p α β iq l, Finset.sum_filter]
  refine Finset.sum_congr rfl fun σ _ => ?_
  split
  · rename_i ok
    refine source_mul_local q p α β σ iq ip t ht ok
      (fun a b => (safeMixed_pos q p σ s ok a b).le) ?_
    exact (Finset.prod_pos fun a _ => Finset.prod_pos fun b _ => Real.sqrt_pos_of_pos
      (oldFactor_pos q p σ ip s (ok.oldLegal q p σ hf) a b)).ne'
  · exact (inadmissible_zero q p α β σ (by assumption)).symm

end Fourier.Triangular
