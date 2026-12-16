import Fourier.FmmSchedule

/-!
# Concrete boxes for the residue computation

The center, binary bin, offset and support are determined by integer
coordinates and the public descriptor. Neither the separation condition
nor the partition of the logarithm is an assumption of the final bound.
-/

namespace Fourier.Fmm
open Moments FiniteExterior Finset

namespace Band
variable {d : ℕ} (b : Band d) (x y : ℕ)

def localOffset : ℤ := 2*((y % b.scale:ℕ):ℤ) + 1 - b.scale
def center : ℤ := 2*b.offset*b.scale + b.localOffset x

theorem offset_bound : |b.localOffset y| < (b.scale:ℤ) := by
  have := Nat.mod_lt y b.scale_pos
  rw [localOffset,abs_lt]
  omega

theorem center_bounds : 3*(b.scale:ℤ) ≤ |b.center x| ∧ |b.center x| ≤ 7*b.scale := by
  have e := abs_lt.mp (b.offset_bound x)
  unfold center
  rcases b.offset_set with h|h|h|h <;> rw [h] <;> norm_num
  all_goals
    first
    | rw [abs_of_nonpos (by omega)]
    | rw [abs_of_nonneg (by omega)]
    constructor <;> omega

theorem center_gap (h : b.Link x y) :
    b.center x-b.localOffset y = 2*((x:ℤ)-y) := by
  rw [center,b.gap h,localOffset,localOffset]
  ring

theorem near_ratio :
    |(b.localOffset y:ℝ) / (b.center x:ℝ)| ≤ 1/3 := by
  have h : 3*(b.scale:ℝ) ≤ |(b.center x:ℝ)| := by exact_mod_cast (b.center_bounds x).1
  have h' : |(b.localOffset y:ℝ)| < (b.scale:ℝ) := by exact_mod_cast b.offset_bound y
  rw [abs_div,div_le_iff₀ (by linarith [abs_nonneg (b.localOffset y:ℝ)] : 0 < |(b.center x:ℝ)|)]
  linarith

def bin := (b.center x).natAbs.log2

theorem center_nat :
    2 ≤ (b.center x).natAbs ∧ (b.center x).natAbs < 2^(d+3) := by
  have e : 3*b.scale ≤ (b.center x).natAbs ∧ (b.center x).natAbs ≤ 7*b.scale := by
    have h := b.center_bounds x
    rw [← Int.natCast_natAbs] at h
    exact_mod_cast h
  have le : b.scale ≤ 2^d := Nat.pow_le_pow_right (by decide) b.1.isLt.le
  have pos := b.scale_pos
  rw [pow_add]
  norm_num
  omega

theorem bin_pos : 1 ≤ b.bin x :=
  (Nat.le_log2 (by have := (b.center_nat x).1; omega : (b.center x).natAbs ≠ 0)).mpr
    (b.center_nat x).1

theorem bin_le : b.bin x ≤ d+2 := by
  have h := b.center_nat x
  exact Nat.le_of_lt_succ ((Nat.log2_lt (by omega : (b.center x).natAbs ≠ 0)).mpr h.2)

theorem bin_bounds :
    2^(b.bin x) ≤ |(b.center x:ℝ)| ∧ |(b.center x:ℝ)| ≤ 2^(b.bin x + 1) := by
  have e : |(b.center x:ℝ)| = ((b.center x).natAbs:ℝ) := by
    rw [← Int.cast_abs,← Int.natCast_natAbs,Int.cast_natCast]
  rw [e]
  have h := (b.center_nat x).1
  have h0 : (b.center x).natAbs ≠ 0 := by omega
  exact ⟨by exact_mod_cast Nat.log2_self_le h0,
    by exact_mod_cast (Nat.lt_log2_self (n := (b.center x).natAbs)).le⟩

end Band

noncomputable section

structure Cloud (a : Plan) (ι : Type*) where
  support : Finset ι
  point : ι → ℕ
  charge : ι → ℝ
  count : support.card ≤ 2*a.K
  bound : ∀ j ∈ support, point j < 2^a.d
  unit : ∀ j ∈ support, |charge j| ≤ 1

namespace Cloud

variable {a : Plan} {ι : Type*} (u : Cloud a ι) (x : ℕ)

def boxData (b : Band a.d) : Box a ι where
  support := u.support.filter (fun j => b.Link x (u.point j))
  offset j := b.localOffset (u.point j)
  charge := u.charge
  c := b.center x
  bin := b.bin x
  positive := b.bin_pos x
  depth := b.bin_le x
  lower := (b.bin_bounds x).1
  upper := (b.bin_bounds x).2
  count := (card_filter_le _ _).trans u.count
  unit j hj := u.unit j (mem_filter.mp hj).1
  far j _ := b.near_ratio x (u.point j)

def logTerm (j : ι) := u.charge j * Real.log |(x:ℝ) - u.point j|
def potential := ∑ j ∈ u.support, u.logTerm x j

theorem box_exact (b : Band a.d) :
    (u.boxData x b).exactLog =
      ∑ j ∈ u.support, if b.Link x (u.point j) then u.logTerm x j else 0 := by
  rw [← sum_filter]
  apply sum_congr rfl
  intro j hj
  have h := b.center_gap x (u.point j) (mem_filter.mp hj).2
  have e : (b.center x:ℝ) - b.localOffset (u.point j) = 2*((x:ℝ) - u.point j) := by
    exact_mod_cast h
  change u.charge j * Real.log (|(b.center x:ℝ) - b.localOffset (u.point j)| / 2) = _
  rw [e,abs_mul,abs_of_pos (by norm_num : (0:ℝ) < 2),mul_div_cancel_left₀ _ (by norm_num)]
  rfl

theorem sum_exact (hx : x < 2^a.d) :
    (∑ b : Band a.d, (u.boxData x b).exactLog) = u.potential x := by
  simp_rw [box_exact]
  rw [sum_comm,potential]
  apply sum_congr rfl
  intro j hj
  by_cases h : Far x (u.point j) 0
  · obtain ⟨b,_,hb⟩ := Band.find_link hx (u.bound j hj) h
    rw [sum_eq_single b,if_pos hb]
    · intro c _ hc
      exact if_neg (fun h' => hc (Band.link_unique h' hb))
    · simp
  · have miss (b : Band a.d) : ¬ b.Link x (u.point j) :=
      fun hg => h (far_down (b.link_far hg) (Nat.zero_le _))
    have e : |(x:ℝ) - u.point j| = 0 ∨ |(x:ℝ) - u.point j| = 1 := by
      simp only [Far,box,pow_zero,Nat.div_one] at h
      rcases lt_trichotomy x (u.point j) with e|e|e
      · have h' : (u.point j:ℝ) = x+1 := by exact_mod_cast (show u.point j = x+1 by omega)
        right
        rw [h',abs_of_nonpos (by linarith)]
        ring
      · left; simp [e]
      · have h' : (x:ℝ) = u.point j+1 := by exact_mod_cast (show x = u.point j+1 by omega)
        right
        rw [h',abs_of_nonneg (by linarith)]
        ring
    rcases e with e|e <;> simp [miss,logTerm,e]

def approximate (sign : ℝ) :=
  nearest a.B (a.taylor (sign * ∑ b : Band a.d, (u.boxData x b).approxLog))

theorem relative (hx : x < 2^a.d) {s v : ℝ} (hs : |s| = 1)
    (hlog : Real.log v = s*u.potential x) (lo : tol (2*a.d) ≤ v) (hi : v ≤ 2^(2*a.d)) :
    |u.approximate x s - v| ≤ a.u/16*v := by
  refine residue Finset.univ (u.boxData x) ?_ hs ?_ lo hi
  · rw [Finset.card_univ,card_bands]
  · rw [sum_exact _ _ hx,hlog]

end Cloud
end
end Fourier.Fmm
