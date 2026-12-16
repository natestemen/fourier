import Fourier.FiniteExterior
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-!
# Dyadic residue masses from shared power moments

A box carries its signed charges and centered source coordinates. The
geometric inputs are the box separation, the binary bin of the center,
and the identity between the sum of exact boxes and the log of the mass.
All truncation and rounding errors below are derived.
-/

noncomputable section
namespace Fourier.Moments
open Finset FiniteExterior

def oddSeries (p : ℕ) (x : ℝ) :=
  2 * ∑ i ∈ range p, x ^ (2*i+1) / (2*i+1)

def powerSeries (p : ℕ) (x : ℝ) :=
  ∑ i ∈ range p, x ^ (i+1) / (i+1)

private theorem small_pow {x : ℝ} (h : |x| ≤ 1/3) (p : ℕ) :
    |x| ^ p ≤ tol p := by
  unfold tol
  rw [← one_pow p (M := ℝ), ← div_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (by linarith) _

theorem odd_error {x : ℝ} (h : |x| ≤ 1/3) (p : ℕ) :
    |oddSeries p x - Real.log ((1+x)/(1-x))| ≤ tol p := by
  have hx : x ^ 2 ≤ 1/9 := by
    rw [← sq_abs]; nlinarith [abs_nonneg x]
  have h' := Real.sum_range_sub_log_div_le (by linarith : |x| < 1) p
  unfold oddSeries
  rw [abs_sub_comm, show ∀ a b : ℝ, a - 2*b = 2*(1/2*a-b) by intros; ring, abs_mul,
    abs_of_pos (by norm_num : (0:ℝ) < 2)]
  apply (mul_le_mul_of_nonneg_left h' (by norm_num : (0:ℝ) ≤ 2)).trans
  rw [← mul_div_assoc, div_le_iff₀ (by linarith), pow_succ]
  have hpow : |x| ^ (2*p) ≤ tol p := by
    exact (pow_le_pow_of_le_one (abs_nonneg _) (by linarith) (by omega : p ≤ 2*p)).trans
      (small_pow h p)
  calc
    _ ≤ 2 * (tol p * (1/3)) := by have := tol_nonneg p; gcongr
    _ ≤ _ := by nlinarith only [mul_le_mul_of_nonneg_left hx (tol_nonneg p), tol_nonneg p]

theorem power_error {x : ℝ} (h : |x| ≤ 1/3) (p : ℕ) :
    |powerSeries p x + Real.log (1-x)| ≤ tol p := by
  apply (Real.abs_log_sub_add_sum_range_le (by linarith : |x| < 1) p).trans
  rw [div_le_iff₀ (by linarith), pow_succ]
  exact mul_le_mul (small_pow h p) (by linarith) (abs_nonneg _) (tol_nonneg _)

def ratio (r : ℕ) (c : ℝ) := (|c| - 2^r) / (|c| + 2^r)

def center (p r : ℕ) (c : ℝ) :=
  ((r:ℝ)-1) * oddSeries p (1/3) + oddSeries p (ratio r c)

theorem center_error {r d : ℕ} {c : ℝ} (hr : 1 ≤ r) (hd : r ≤ d+2)
    (lo : 2 ^ r ≤ |c|) (hi : |c| ≤ 2 ^ (r+1)) (p : ℕ) :
    |center p r c - Real.log (|c|/2)| ≤ (d+2 : ℝ) * tol p := by
  have hc : 0 < |c| := lt_of_lt_of_le (by positivity) lo
  have hq : |ratio r c| ≤ 1/3 := by
    unfold ratio
    rw [abs_of_nonneg (div_nonneg (sub_nonneg.mpr lo) (by positivity)),
      div_le_div_iff₀ (by positivity) (by norm_num)]
    rw [pow_succ] at hi
    linarith
  have hq' : (1 + ratio r c) / (1 - ratio r c) = |c| / 2^r := by
    unfold ratio
    have hn : 1 - (|c| - 2^r) / (|c| + 2^r) ≠ 0 := by
      refine ne_of_gt (sub_pos.mpr ((div_lt_one (by positivity)).mpr ?_))
      linarith [show (0:ℝ) < 2^r by positivity]
    field_simp
    ring
  have hr' : (1:ℝ) ≤ r := by exact_mod_cast hr
  have hd' : (r:ℝ) ≤ d + 2 := by exact_mod_cast hd
  have h1 := odd_error (x := 1/3) (by norm_num) p
  rw [show (1+(1:ℝ)/3)/(1-1/3) = 2 by norm_num] at h1
  have h2 := odd_error hq p
  rw [hq', Real.log_div hc.ne' (by positivity), Real.log_pow] at h2
  rw [Real.log_div hc.ne' (by norm_num)]
  unfold center
  rw [show ∀ x y z t : ℝ, ((r:ℝ)-1)*x + y - (z-t) =
      ((r:ℝ)-1)*(x-t) + (y - (z-r*t)) by intros; ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr hr')]
  apply (add_le_add (mul_le_mul_of_nonneg_left h1 (sub_nonneg.mpr hr')) h2).trans
  nlinarith only [mul_le_mul_of_nonneg_right hd' (tol_nonneg p)]

/-- Downward rounding for the log boxes. -/
def down (p : ℕ) (x : ℝ) := (⌊x * 2^p⌋ : ℝ) / 2^p

theorem down_error (x : ℝ) (p : ℕ) : |down p x - x| ≤ tol p := by
  unfold down tol
  rw [abs_le]
  constructor
  · rw [le_sub_iff_add_le, le_div_iff₀ (by positivity), add_mul, neg_mul,
      div_mul_cancel₀ _ (by positivity)]
    linarith [Int.lt_floor_add_one (x * 2^p)]
  · have h := (div_le_iff₀ (by positivity : (0:ℝ) < 2^p)).mpr (Int.floor_le (x * 2^p))
    exact (sub_nonpos.mpr h).trans (by positivity)

/-- The output mass is rounded to nearest, with half ties rounded up. -/
def nearest (p : ℕ) (x : ℝ) := down p (x + tol (p+1))

theorem nearest_error (x : ℝ) (p : ℕ) : |nearest p x - x| ≤ tol (p+1) := by
  have h : tol p = 2 * tol (p+1) := by unfold tol; rw [pow_succ]; field_simp
  have hd := (abs_le.mp (down_error (x + tol (p+1)) p)).1
  have hu : nearest p x ≤ x + tol (p+1) :=
    (div_le_iff₀ (by positivity : (0:ℝ) < 2^p)).mpr (Int.floor_le _)
  change -(tol p) ≤ nearest p x - _ at hd
  rw [abs_le]
  constructor <;> linarith

/-- Legal box data, independent of the particular merge implementation.
A masked coordinate can be omitted from the finite support. -/
structure Box (a : Plan) (ι : Type*) where
  support : Finset ι
  offset : ι → ℝ
  charge : ι → ℝ
  c : ℝ
  bin : ℕ
  positive : 1 ≤ bin
  depth : bin ≤ a.d + 2
  lower : 2 ^ bin ≤ |c|
  upper : |c| ≤ 2 ^ (bin + 1)
  count : support.card ≤ 2 * a.K
  unit : ∀ i ∈ support, |charge i| ≤ 1
  far : ∀ i ∈ support, |offset i / c| ≤ 1/3

namespace Box
variable {a : Plan} {ι : Type*} (b : Box a ι)

def moment (k : ℕ) := ∑ i ∈ b.support, b.charge i * b.offset i ^ k

def exactLog := ∑ i ∈ b.support, b.charge i * Real.log (|(b.c - b.offset i)| / 2)

/-- All `p+1` shared moments are used once, before the single rounding. -/
def polynomial := b.moment 0 * center a.p b.bin b.c -
    ∑ k ∈ range a.p, b.moment (k+1) / ((k+1:ℝ) * b.c^(k+1))

def approxLog := down a.p b.polynomial

theorem expand : b.polynomial = ∑ i ∈ b.support, b.charge i *
    (center a.p b.bin b.c - powerSeries a.p (b.offset i / b.c)) := by
  unfold polynomial moment powerSeries
  simp only [pow_zero, mul_one, mul_sub, sum_sub_distrib, Finset.sum_mul,
    Finset.mul_sum, Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro k _
  rw [div_pow, div_mul_eq_div_div, div_right_comm, mul_div_assoc, mul_div_assoc]

theorem split_log {i : ι} (hi : i ∈ b.support) :
    Real.log (|b.c - b.offset i| / 2) =
      Real.log (|b.c|/2) + Real.log (1 - b.offset i / b.c) := by
  have hc : 0 < |b.c| := lt_of_lt_of_le (by positivity) b.lower
  have hc' := abs_pos.mp hc
  have hq : 0 < 1 - b.offset i / b.c := by
    linarith [(le_abs_self _).trans (b.far i hi)]
  rw [← Real.log_mul (by positivity) hq.ne']
  congr 1
  rw [show b.c - b.offset i = b.c * (1 - b.offset i / b.c) by field_simp,
    abs_mul, abs_of_pos hq]
  ring

theorem error :
    |b.approxLog - b.exactLog| ≤ ((2 * a.K * (a.d + 6) : ℕ) : ℝ) * tol a.p := by
  have ht := tol_nonneg a.p
  have hh : |b.polynomial - b.exactLog| ≤
      (b.support.card : ℝ) * ((a.d+3:ℝ) * tol a.p) := by
    rw [b.expand, exactLog, ← sum_sub_distrib, ← nsmul_eq_mul, ← sum_const]
    apply (abs_sum_le_sum_abs _ _).trans
    apply sum_le_sum
    intro i hi
    rw [b.split_log hi, ← mul_sub, abs_mul]
    apply le_trans (mul_le_mul_of_nonneg_right (b.unit i hi) (abs_nonneg _))
    rw [one_mul, show ∀ w x y z : ℝ, w - x - (y + z) = w - y - (x + z) by intros; ring]
    apply (abs_sub _ _).trans
    apply (add_le_add (center_error b.positive b.depth b.lower b.upper a.p)
      (power_error (b.far i hi) a.p)).trans
    exact le_of_eq (by ring)
  have h2 : (b.support.card : ℝ) ≤ 2 * a.K := by exact_mod_cast b.count
  have hk : (1:ℝ) ≤ a.K := by exact_mod_cast a.positive
  rw [show b.approxLog - b.exactLog =
      (down a.p b.polynomial - b.polynomial) + (b.polynomial - b.exactLog) by
        unfold approxLog; ring]
  apply (abs_add_le _ _).trans
  apply (add_le_add (down_error _ _) hh).trans
  push_cast
  have hm := mul_le_mul_of_nonneg_right h2
    (show 0 ≤ (a.d+3:ℝ) * tol a.p by positivity)
  linarith only [hm, mul_le_mul_of_nonneg_right hk ht, ht]

end Box

variable {a : Plan} {ι κ : Type*}

/-- The full numerical pipeline for a finite set of separated boxes.
The sign selects either kind of interlacing node. -/
theorem residue (I : Finset κ) (boxes : κ → Box a ι) (hc : I.card ≤ 4 * a.d)
    {sign m : ℝ} (hs : |sign| = 1)
    (hlog : Real.log m = sign * ∑ i ∈ I, (boxes i).exactLog)
    (hlo : tol (2 * a.d) ≤ m) (hhi : m ≤ 2 ^ (2 * a.d)) :
    |nearest a.B (a.taylor (sign * ∑ i ∈ I, (boxes i).approxLog)) - m| ≤ a.u / 16 * m := by
  apply a.rounded_mass hlo hhi _ (nearest_error _ _)
  rw [hlog, ← mul_sub, abs_mul, hs, one_mul]
  exact a.log_boxes I _ _ hc (fun i _ => (boxes i).error)

end Fourier.Moments
