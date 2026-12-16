import Fourier.DigitCounts

/-!
# Telescoping square-root weights in the digit tree

Weights are evaluated directly on the complete binary register. At
depth r the low r bits are zero and the mass of each remaining prefix
is the size of its intersection with the allowed interval.
-/

noncomputable section
namespace Fourier.CliffordT.Digit.Request
open Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Boolean.Compare Real

variable {n m : ℕ} (q : Request n m) (i : Fin m) (x : Bits n)

def ready (r : ℕ) (x : Bits n) : Prop := ∀ j : Fin m, j.val < r → x (q.digit j) = false

instance (r : ℕ) : Decidable (q.ready r x) := by unfold ready; infer_instance

theorem ready_next : q.ready (i.val+1) x ↔ q.ready i.val x ∧ x (q.digit i) = false := by
  constructor
  · exact fun h => ⟨fun j hj => h j (by omega),h i (by omega)⟩
  · rintro ⟨h,e⟩ j hj
    by_cases u : j = i
    · exact u ▸ e
    · exact h j (by omega)

theorem ready_flip :
    q.ready i.val (flip (q.digit i) x) ↔ q.ready i.val x := by
  have e (j : Fin m) (h : j.val < i.val) :
      flip (q.digit i) x (q.digit j) = x (q.digit j) :=
    flip_other (q.digit.injective.ne (by omega)) _
  exact ⟨fun h j hj => (e j hj).symm.trans (h j hj),fun h j hj => (e j hj).trans (h j hj)⟩

theorem start_flip : q.start i (flip (q.digit i) x) = q.start i x := by
  apply congrArg value
  funext j
  unfold high
  split
  · next h => exact flip_other (q.digit.injective.ne h.ne') _
  · rfl

theorem rank_of_ready (h : q.ready i.val x) :
    q.rank x = q.start i x + 2^i.val*(x (q.digit i)).toNat := by
  rw [rank,start,value_sum,value_sum]
  have e (j : Fin m) :
      2^j.val*((x ∘ q.digit) j).toNat = 2^j.val*(q.high i x j).toNat +
        (if i = j then 2^i.val*(x (q.digit i)).toNat else 0) := by
    rcases lt_trichotomy i j with t|t|t
    · simp [high,t,t.ne]
    · subst j; simp [high]
    · simp [high,t.not_gt,t.ne',h j t]
  simp_rw [e]
  simp [Finset.sum_add_distrib]

def prefixWeight (r : ℕ) (x : Bits n) : ℝ :=
  if q.ready r x then √((min (q.range x - q.rank x) (2^r):ℕ):ℝ) / √(q.range x:ℝ) else 0

theorem weight_start :
    q.prefixWeight m x = if q.ready m x then 1 else 0 := by
  by_cases h : q.ready m x
  · have e : x ∘ q.digit = fun _ => false := funext fun j => h j j.isLt
    have hz : q.rank x = 0 := by simp [rank,e,value_sum]
    have hp : (0:ℝ) < q.range x := by exact_mod_cast q.range_pos x
    rw [prefixWeight,if_pos h,if_pos h,hz,Nat.sub_zero,min_eq_left (q.range_le x),
      div_self (Real.sqrt_ne_zero'.mpr hp)]
  · simp [prefixWeight,h]

theorem weight_end :
    q.prefixWeight 0 x = if q.rank x < q.range x then 1/√(q.range x:ℝ) else 0 := by
  have h : q.ready 0 x := fun _ h => by omega
  rw [prefixWeight,if_pos h,pow_zero]
  split
  · next t =>
    rw [min_eq_right (by omega),Nat.cast_one,Real.sqrt_one]
  · next t =>
    simp [Nat.sub_eq_zero_of_le (not_lt.mp t)]

theorem weight_before (h : q.ready i.val x) :
    q.prefixWeight (i.val+1) x =
      if x (q.digit i) then 0 else √(q.total i x:ℝ) / √(q.range x:ℝ) := by
  have e := q.rank_of_ready i x h
  cases u : x (q.digit i) <;> simp [prefixWeight,ready_next,h,u,e,total]

private theorem cos_count (l t : ℕ) (hl : l ≤ t) :
    cos (desired true l t) * √(t:ℝ) = √(l:ℝ) := by
  rcases hl.eq_or_lt with h|h
  · subst l; simp [desired]
  · rw [desired,if_pos rfl,if_pos h,mul_comm]
    exact target_cos h

private theorem sin_count (l t : ℕ) (hl : l ≤ t) :
    sin (desired true l t) * √(t:ℝ) = √((t-l:ℕ):ℝ) := by
  rcases hl.eq_or_lt with h|h
  · subst l; simp [desired]
  · rw [desired,if_pos rfl,if_pos h,mul_comm]
    exact target_sin h

theorem weight_after (h : q.ready i.val x) :
    q.prefixWeight i.val x =
      (if x (q.digit i) then sin (q.theta i x) else cos (q.theta i x)) *
        (√(q.total i x:ℝ) / √(q.range x:ℝ)) := by
  have e := q.rank_of_ready i x h
  have le : q.first i x ≤ q.total i x := min_le_left _ _
  rw [prefixWeight,if_pos h,← mul_div_assoc,theta]
  cases u : x (q.digit i)
  · have hr : min (q.range x-q.rank x) (2^i.val) = q.first i x := by
      simp only [e,u,Bool.toNat_false,mul_zero,add_zero,first,total,pow_succ]
      omega
    rw [if_neg (by decide : ¬false = true),cos_count _ _ le,hr]
  · have hr : min (q.range x-q.rank x) (2^i.val) = q.total i x - q.first i x := by
      simp only [e,u,Bool.toNat_true,mul_one,first,total,pow_succ]
      omega
    rw [if_pos rfl,sin_count _ _ le,hr]

/-- Matrix row formula for arbitrary complex amplitudes constant across
the two children. The inactive branch when both masses vanish is included. -/
theorem telescope (z : ℂ) :
    (cos (q.theta i x):ℂ) * ((q.prefixWeight (i.val+1) x:ℂ)*z) +
      (sin (q.theta i x):ℂ) *
        (if x (q.digit i) then (q.prefixWeight (i.val+1) (flip (q.digit i) x):ℂ)*z
          else -((q.prefixWeight (i.val+1) (flip (q.digit i) x):ℂ)*z)) =
      (q.prefixWeight i.val x:ℂ)*z := by
  by_cases h : q.ready i.val x
  · have hf := (q.ready_flip i x).mpr h
    have t : q.total i (flip (q.digit i) x) = q.total i x := by
      rw [total,total,start_flip,range_flip]
    rw [q.weight_after i x h,q.weight_before i x h,q.weight_before i _ hf,t,
      q.range_flip,flip_self]
    cases x (q.digit i) <;> simp [mul_assoc]
  · have hf := mt (q.ready_flip i x).mp h
    have hn := mt (q.ready_next i x).mp (by simp [h])
    have hnf := mt (q.ready_next i (flip (q.digit i) x)).mp (by simp [hf])
    simp [prefixWeight,h,hn,hnf]

end Fourier.CliffordT.Digit.Request
