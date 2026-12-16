import Fourier.Rates

/-!
# Uniform corner count inside an active panel

Use the distinct positive row lengths of the intermediate shape. Group
rows by the length of the rounded endpoint, in multiples of the virtual
suffix length. The cutoff is a quotient of the panel scales, so the proof
does not require rounding an independent long-row threshold.
-/

noncomputable section
namespace Fourier.PanelScale

open Finset

def Z (b N : ℕ) := (b : ℝ) ^ (1/5 : ℝ) * (N : ℝ) ^ (3/10 : ℝ)
def L (b N : ℕ) := Z b N ^ 2 / Real.sqrt N

variable {b N : ℕ}

theorem Z_pos (hb : 0 < b) (hN : 0 < N) : 0 < Z b N := by unfold Z; positivity

theorem work (hb : 0 < b) (N : ℕ) :
    (b : ℝ) * Z b N = q b * (N : ℝ) ^ (3/10 : ℝ) := by
  unfold Z q
  rw [← mul_assoc, show (6/5 : ℝ) = 1 + 1/5 by norm_num,
    Real.rpow_add (by positivity), Real.rpow_one]

theorem space (b N : ℕ) : Z b N ^ 2 = z b * (N : ℝ) ^ (3/5 : ℝ) := by
  unfold Z z
  rw [mul_pow, ← Real.rpow_mul_natCast (by positivity),
    ← Real.rpow_mul_natCast (by positivity)]
  norm_num

theorem tenth (b N : ℕ) : Z b N ^ 10 = (b : ℝ)^2 * (N : ℝ)^3 := by
  unfold Z
  rw [mul_pow, ← Real.rpow_mul_natCast (by positivity),
    ← Real.rpow_mul_natCast (by positivity)]
  norm_num

theorem fifth (b N : ℕ) :
    Z b N ^ 5 = (b : ℝ) * N * Real.sqrt N := by
  apply le_antisymm
  · apply (pow_le_pow_iff_left₀ (by unfold Z; positivity) (by positivity)
      (show (2 : ℕ) ≠ 0 by decide)).mp
    rw [← pow_mul, show 5 * 2 = 10 by decide, tenth, mul_pow, Real.sq_sqrt (by positivity)]
    exact le_of_eq (by ring)
  · apply (pow_le_pow_iff_left₀ (by positivity) (by unfold Z; positivity)
      (show (2 : ℕ) ≠ 0 by decide)).mp
    rw [← pow_mul, show 5 * 2 = 10 by decide, tenth, mul_pow, Real.sq_sqrt (by positivity)]
    exact le_of_eq (by ring)

theorem below (hb : 0 < b) (hN : 0 < N) (h : N^3 ≤ b^8) : Z b N ≤ b := by
  apply (pow_le_pow_iff_left₀ (Z_pos hb hN).le (by positivity)
    (show (10:ℕ) ≠ 0 by decide)).mp
  rw [tenth, show 10 = 2 + 8 by decide, pow_add]
  exact mul_le_mul_of_nonneg_left (by exact_mod_cast h) (by positivity)

theorem above (h : b ≤ N) : (b : ℝ) ≤ Z b N ^ 2 := by
  apply (pow_le_pow_iff_left₀ (by positivity) (sq_nonneg _)
    (show (5:ℕ) ≠ 0 by decide)).mp
  rw [← pow_mul, show 2 * 5 = 10 by decide, tenth, show 5 = 2 + 3 by decide, pow_add]
  exact mul_le_mul_of_nonneg_left (by exact_mod_cast Nat.pow_le_pow_left h 3) (by positivity)

theorem grid (b : ℕ) : Z b b = Real.sqrt b := by
  by_cases h : b = 0
  · subst b; norm_num [Z]
  unfold Z
  rw [← Real.rpow_add (by positivity), Real.sqrt_eq_rpow]
  norm_num

/-- A set of distinct nonnegative deletion counts costs at least a staircase. -/
theorem staircase (s : Finset ℕ) :
    s.card ^ 2 ≤ 2 * (∑ i ∈ s, i) + s.card := by
  induction s using Finset.induction_on_max with
  | empty => simp
  | insert a s h ih =>
    have hcard : s.card ≤ a := by
      simpa using card_le_card (show s ⊆ range a from fun x hx => mem_range.mpr (h x hx))
    have ha : a ∉ s := fun ha => (lt_irrefl a) (h a ha)
    rw [card_insert_of_notMem ha, sum_insert ha]
    nlinarith

variable {ι : Type*}

/-- For the short plateaus, `floor(Z²/b)` possible lengths and at most
`b` deletions suffice. Count each *distinct* deletion once in its plateau. -/
private theorem short_count (P : Finset ℕ) (loss : ℕ → Finset ℕ)
    {x : ℝ} (hx : 0 < x) (hx' : x ≤ b) (hp : (P.card : ℝ) * b ≤ x^2)
    (hd : ∑ j ∈ P, ∑ i ∈ loss j, i ≤ b) :
    ((∑ j ∈ P, (loss j).card : ℕ) : ℝ) ≤ 2 * x := by
  have hb : 0 < (b : ℝ) := hx.trans_le hx'
  have hpx : (P.card : ℝ) ≤ x := by
    apply le_of_mul_le_mul_right _ hb
    exact hp.trans (by nlinarith)
  let c := ∑ j ∈ P, (loss j).card
  have hc : c ^ 2 ≤ P.card * (2 * b + c) := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq P (fun _ => (1:ℕ)) (fun j => (loss j).card)
    simp only [one_mul, one_pow, sum_const, smul_eq_mul, mul_one] at h
    apply h.trans
    apply Nat.mul_le_mul_left
    apply le_trans (sum_le_sum (fun j (_ : j ∈ P) => staircase (loss j)))
    rw [sum_add_distrib, ← Finset.mul_sum]
    exact Nat.add_le_add_right (Nat.mul_le_mul_left _ hd) _
  have hc' : (c : ℝ)^2 ≤ P.card * (2 * (b : ℝ) + c) := by exact_mod_cast hc
  change (c : ℝ) ≤ 2 * x
  by_contra! h
  nlinarith only [hc', hp, mul_le_mul_of_nonneg_right hpx (Nat.cast_nonneg (α := ℝ) c),
    mul_pos (sub_pos.mpr h) (show 0 < (c : ℝ) + x by positivity)]

/-- `rows` contains the positive rows of an arbitrary active subshape.
The rounded endpoint has row lengths `l * band i`. No order hypothesis
on the rows, nor a restriction on the order of deletions, is needed. -/
theorem corners (hb : 0 < b) (hN : 0 < N) (hcut : N^3 ≤ b^8)
    (rows : Finset ι) (band value : ι → ℕ) (l : ℕ) (hl : L b N ≤ l)
    (area : ∑ i ∈ rows, l * band i ≤ N)
    (positive : ∀ i ∈ rows, 0 < value i)
    (inside : ∀ i ∈ rows, value i ≤ l * band i)
    (deleted : ∑ i ∈ rows, (l * band i - value i) ≤ b) :
    ((rows.image value).card : ℝ) ≤ 3 * Z b N := by
  classical
  let x := Z b N
  have hx : 0 < x := Z_pos hb hN
  have hb' : 0 < (b : ℝ) := by positivity
  let k := ⌊x ^ 2 / (b : ℝ)⌋₊
  let P := Icc 1 k
  let S := rows.filter fun i => band i ≤ k
  let T := rows.filter fun i => ¬band i ≤ k
  let loss (i : ι) := l * band i - value i
  let sets (j : ℕ) := (S.filter (fun i => band i = j)).image loss
  have hp : (P.card : ℝ) * b ≤ x ^ 2 := by
    simp only [P, Nat.card_Icc, Nat.add_sub_cancel]
    exact (le_div_iff₀ hb').mp (Nat.floor_le (by positivity))
  have hm : ∀ i ∈ S, band i ∈ P := by
    intro i hi
    obtain ⟨hir, hik⟩ := mem_filter.mp hi
    apply mem_Icc.mpr
    refine ⟨?_, hik⟩
    have hv := positive i hir
    have hu := inside i hir
    by_contra! hc
    rw [show band i = 0 by omega, mul_zero] at hu
    omega
  have hd : ∑ j ∈ P, ∑ i ∈ sets j, i ≤ b := by
    calc
      _ ≤ ∑ j ∈ P, ∑ i ∈ S with band i = j, loss i := by
        apply sum_le_sum
        intro j _
        exact sum_image_le_of_nonneg (f := fun i : ℕ => i) (fun _ _ => Nat.zero_le _)
      _ = ∑ i ∈ S, loss i := sum_fiberwise_of_maps_to hm loss
      _ ≤ ∑ i ∈ rows, loss i := sum_le_sum_of_subset_of_nonneg
        (filter_subset _ _) (fun _ _ _ => Nat.zero_le _)
      _ ≤ b := deleted
  have hs : ((S.image value).card : ℝ) ≤ 2 * x := by
    apply le_trans _ (short_count P sets hx (below hb hN hcut) hp hd)
    apply Nat.cast_le.mpr
    let restored (j : ℕ) := (sets j).image (fun d => l * j - d)
    have hs' : S.image value ⊆ P.biUnion restored := by
      intro v hv
      obtain ⟨i, hi, rfl⟩ := mem_image.mp hv
      apply mem_biUnion.mpr
      refine ⟨band i, hm i hi, mem_image.mpr ⟨loss i, ?_, ?_⟩⟩
      · exact mem_image.mpr ⟨i, mem_filter.mpr ⟨hi, rfl⟩, rfl⟩
      · exact Nat.sub_sub_self (inside i (mem_filter.mp hi).1)
    exact (card_le_card hs').trans (card_biUnion_le.trans
      (sum_le_sum (fun j _ => card_image_le)))
  have ht : ((T.image value).card : ℝ) ≤ x := by
    have hl' : (N : ℝ) * b ≤ (l : ℝ) * x ^ 3 := by
      apply le_of_mul_le_mul_right _ hx
      calc
        _ = x ^ 5 / Real.sqrt N * x := by
          rw [show x ^ 5 = _ from fifth b N, mul_div_cancel_right₀ _ (by positivity)]
          ring
        _ = L b N * x ^ 3 * x := by unfold L; change _ = x ^ 2 / _ * _ * _; ring
        _ ≤ _ := by gcongr
    have hlong : (T.card : ℝ) * x ^ 2 * l ≤ (N : ℝ) * b := by
      calc
        _ = ∑ _i ∈ T, x ^ 2 * (l : ℝ) := by rw [sum_const, nsmul_eq_mul]; ring
        _ ≤ ∑ i ∈ T, ((l * band i : ℕ) : ℝ) * b := by
          apply sum_le_sum
          intro i hi
          have hi' : (k:ℝ) + 1 ≤ band i := by
            exact_mod_cast Nat.lt_of_not_ge (mem_filter.mp hi).2
          have hc : x^2 ≤ (band i : ℝ) * b :=
            (div_le_iff₀ hb').mp ((Nat.lt_floor_add_one _).le.trans hi')
          push_cast
          exact (mul_le_mul_of_nonneg_right hc (Nat.cast_nonneg l)).trans_eq (by ring)
        _ ≤ (N : ℝ) * b := by
          rw [← sum_mul, ← Nat.cast_sum]
          apply mul_le_mul_of_nonneg_right _ hb'.le
          exact Nat.cast_le.mpr ((sum_le_sum_of_subset_of_nonneg
            (filter_subset _ _) (fun _ _ _ => Nat.zero_le _)).trans area)
    have hlpos : 0 < (l : ℝ) := lt_of_lt_of_le (by unfold L; unfold Z; positivity) hl
    apply le_trans (Nat.cast_le.mpr card_image_le)
    apply le_of_mul_le_mul_right _ (show 0 < x^2 * l by positivity)
    rw [← mul_assoc]
    exact (hlong.trans hl').trans_eq (by ring)
  have hu : S ∪ T = rows := filter_union_filter_not_eq _ _
  rw [← hu, image_union]
  apply le_trans (Nat.cast_le.mpr (card_union_le _ _))
  rw [Nat.cast_add]
  change _ ≤ 3 * x
  linarith only [hs, ht]

end Fourier.PanelScale
