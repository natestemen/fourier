import Fourier.Accuracy
import Fourier.Amplification
import Mathlib.Tactic.GCongr

/-!
# Finite precision for the exterior primitive

The target is first rounded down to a dyadic, as in §2 of
`docs/qft/compiler/exterior-resources.md`. The estimates are uniform in the
padded capacity and depth. The arithmetic and synthesis hybrids are separate
because the latter runs on physical states, including dirty signals.
-/

noncomputable section
namespace Fourier.FiniteExterior

open Layout Hybrid

/-- Capacity, coordinate depth and requested fractional bits. -/
structure Plan where
  K : ℕ
  d : ℕ
  r : ℕ
  positive : 1 ≤ K

def width (a : ℕ) := ceilLog (a + 1)

namespace Plan

variable (a : Plan)

def D := 2 + a.d + width a.K + a.r
def J := 2 ^ ceilLog (4 * a.d + 4)
def rounds := 4 * a.J
def f := width a.K
def C := 8 * a.K * (a.d + 1) * (8 * a.rounds + 2) + 4 * a.K * a.f
def b := max 8 (a.r + ceilLog (2 * a.C))
def B := a.b + 2 * a.d + 4
def p := a.B + 4 * a.d + width (2 * a.K) + 2 * width a.d + 16
def launches := 4 * a.rounds + 2
def S := a.K * (a.b + 1) * (a.launches * (a.d + 1) + 2 * a.f)
def s := a.r + ceilLog (2 * a.S)
def u := tol a.b
def δ := tol a.s
def launchError := 8 * ((a.d : ℝ) + 1) * a.u
def particleError := (8 * (a.rounds : ℝ) + 2) * a.launchError

theorem slots {calls levels wedge increments : ℕ}
    (hc : calls ≤ 4 * a.rounds + 2) (hl : levels ≤ a.d + 1)
    (hw : wedge ≤ 2 * a.f) (hi : increments ≤ a.b + 1) :
    (a.K * calls * levels + a.K * wedge) * increments ≤ a.S := by
  calc
    _ = a.K * increments * (calls * levels + wedge) := by ring
    _ ≤ a.S := by unfold S launches; gcongr

private theorem half {n m k : ℕ} (h : k + ceilLog (2 * n) ≤ m) :
    (n : ℝ) * tol m ≤ tol k / 2 := by
  have hn : 2 * (n : ℝ) ≤ 2 ^ ceilLog (2 * n) := by exact_mod_cast ceilLog_cover (2 * n)
  have le : 2 * (n : ℝ) * 2 ^ k ≤ 2 ^ m := by
    apply le_trans _ (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) h)
    rw [pow_add, mul_comm _ ((2 : ℝ) ^ k)]
    gcongr
  unfold tol
  rw [mul_one_div, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

theorem arithmetic : (a.C : ℝ) * a.u ≤ tol a.r / 2 :=
  half (le_max_right _ _)

theorem synthesis : (a.S : ℝ) * a.δ ≤ tol a.r / 2 :=
  half le_rfl

theorem unit_small : a.u ≤ 1 / 256 := by
  have hb : 8 ≤ a.b := le_max_left _ _
  unfold u tol
  apply one_div_le_one_div_of_le (by norm_num)
  convert (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) hb) using 1; norm_num

/-- Count boundary rotations for both wedges separately from the clean
one-particle estimate. -/
theorem total :
    a.K * a.particleError + ((2 * a.K * a.f : ℕ) : ℝ) * (3 * a.u / 2) +
      a.S * a.δ ≤ tol a.r := by
  have h : 0 ≤ (a.K : ℝ) * a.f * a.u :=
    mul_nonneg (by positivity) (tol_nonneg _)
  have har := a.arithmetic
  unfold C at har
  unfold particleError launchError
  push_cast at har ⊢
  linarith only [har, a.synthesis, h]

/-- `p` includes guard bits for the log perturbation and the exponential tail. -/
def logCoeff := 4 * a.d * (2 * a.K) * (a.d + 6)
def logError := (a.logCoeff : ℝ) * tol a.p

private theorem guard_nat :
    (2 ^ (2 * a.d + 1) * a.logCoeff + 1) * 2 ^ (a.B + 2) < 2 ^ a.p := by
  let q := 4 * a.d + 1 + width (2 * a.K) + 2 * width a.d
  have hk : 2 * a.K ≤ 2 ^ width (2 * a.K) :=
    Nat.le_trans (Nat.le_succ _) (ceilLog_cover _)
  have hd : a.d + 1 ≤ 2 ^ width a.d := ceilLog_cover _
  have hc : 2 ^ (2 * a.d + 1) * a.logCoeff ≤ 28 * 2 ^ q := by
    calc
      _ = 4 * 2 ^ (2 * a.d + 1) * (2 * a.K) * (a.d * (a.d + 6)) := by
        unfold logCoeff; ring
      _ ≤ 4 * 2 ^ (4 * a.d + 1) * 2 ^ width (2 * a.K) * (7 * (a.d + 1)^2) := by
        have h : a.d * (a.d + 6) ≤ 7 * (a.d + 1)^2 := by nlinarith
        gcongr <;> omega
      _ ≤ 4 * 2 ^ (4 * a.d + 1) * 2 ^ width (2 * a.K) * (7 * (2 ^ width a.d)^2) := by
        gcongr
      _ = 28 * 2 ^ q := by
        unfold q
        rw [pow_add _ (_ + width _), pow_add _ (4 * a.d + 1),
          Nat.mul_comm 2 (width _), pow_mul]
        ring
  have hq : 0 < 2 ^ q := by positivity
  have hp : a.p = q + 13 + (a.B + 2) := by unfold p q; omega
  rw [hp, pow_add _ (q + 13), pow_add _ q]
  exact Nat.mul_lt_mul_of_pos_right (by omega) (by positivity)

theorem guard :
    2 ^ (2 * a.d + 1) * a.logError + tol a.p < tol (a.B + 2) := by
  unfold logError tol
  rw [← mul_assoc, ← add_one_mul, mul_one_div, div_lt_div_iff₀ (by positivity)
    (by positivity), one_mul]
  exact_mod_cast a.guard_nat

theorem log_small : a.logError < 1 / 4 := by
  have h1 : 1 ≤ (2:ℝ) ^ (2 * a.d + 1) := one_le_pow₀ (by norm_num)
  have h2 : tol (a.B + 2) ≤ 1 / 4 := by
    unfold tol
    apply one_div_le_one_div_of_le (by norm_num)
    convert (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2)
      (show 2 ≤ a.B + 2 by omega)) using 1; norm_num
  have h3 : 0 ≤ a.logError := mul_nonneg (by positivity) (tol_nonneg _)
  linarith only [a.guard, h2, tol_nonneg a.p, mul_le_mul_of_nonneg_right h1 h3]

/-- Pre-round perturbation plus nearest-dyadic rounding, relative to the
smallest nonzero mass. Each bound refers to a different numerical operation. -/
theorem relative_mass {m expApprox series rounded : ℝ}
    (hm : tol (2 * a.d) ≤ m)
    (hlog : |expApprox - m| ≤ 2 ^ (2 * a.d + 1) * a.logError)
    (htail : |series - expApprox| ≤ tol a.p)
    (hround : |rounded - series| ≤ tol (a.B + 1)) :
    |rounded - m| ≤ a.u / 16 * m := by
  have h : |rounded - m| ≤ tol (a.B + 1) + tol a.p + 2 ^ (2 * a.d + 1) * a.logError := by
    rw [show rounded - m = (rounded - series) + (series - expApprox) + (expApprox - m) by ring]
    exact (abs_add_le _ _).trans
      (add_le_add ((abs_add_le _ _).trans (add_le_add hround htail)) hlog)
  have hB : tol (a.B + 1) + tol (a.B + 2) ≤ a.u / 16 * tol (2 * a.d) := by
    unfold tol u B
    simp only [tol, pow_add]
    field_simp
    norm_num
  exact le_trans (by linarith only [h, hB, a.guard])
    (mul_le_mul_of_nonneg_left hm (div_nonneg (tol_nonneg _) (by norm_num)))

/-- The degree-`16p-1` polynomial used by the exact integer computation. -/
def taylor (x : ℝ) := ∑ i ∈ Finset.range (16 * a.p), x ^ i / i.factorial

/-- Scale the first omitted term by `2^(16p)` and compare it to the
positive series for `exp (2p)`. This also handles negative log inputs. -/
theorem taylor_error {x : ℝ} (hx : |x| ≤ a.p) :
    |a.taylor x - Real.exp x| ≤ tol a.p := by
  have hp : 1 ≤ a.p := by unfold p; omega
  have hratio : ‖(x : ℂ)‖ / ((16 * a.p).succ : ℕ) ≤ 1 / 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs, div_le_div_iff₀ (by positivity) (by positivity)]
    push_cast
    linarith
  have htail : |a.taylor x - Real.exp x| ≤ |x| ^ (16 * a.p) / (16 * a.p).factorial * 2 := by
    rw [abs_sub_comm, ← Real.norm_eq_abs, ← Complex.norm_real]
    unfold taylor
    simpa only [Complex.ofReal_sub, Complex.ofReal_exp, Complex.ofReal_sum, Complex.ofReal_div,
      Complex.ofReal_pow, Complex.ofReal_natCast, Complex.norm_real, Real.norm_eq_abs] using
      Complex.exp_bound' hratio
  have hhalf : Real.exp (1 / 2) ≤ 2 :=
    (Real.exp_bound_div_one_sub_of_interval (by norm_num) (by norm_num)).trans (by norm_num)
  have he : Real.exp (2 * a.p) ≤ 2 ^ (4 * a.p) := by
    rw [show (2:ℝ) * a.p = ((4 * a.p : ℕ) : ℝ) * (1/2) by push_cast; ring, Real.exp_nat_mul]
    gcongr
  have hterm := (Real.pow_div_factorial_le_exp (2 * a.p) (by positivity) (16 * a.p)).trans he
  have hs : 2 ^ (16 * a.p) * (|x| ^ (16 * a.p) / (16 * a.p).factorial) ≤ 2 ^ (4 * a.p) := by
    rw [← mul_div_assoc, ← mul_pow]
    apply le_trans _ hterm
    gcongr
  apply htail.trans
  unfold tol
  rw [le_div_iff₀ (by positivity)]
  apply le_of_mul_le_mul_left _ (show (0 : ℝ) < 2 ^ (16 * a.p) by positivity)
  rw [← mul_assoc, ← mul_assoc, mul_one]
  apply le_trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right hs (by norm_num : (0:ℝ) ≤ 2)) (by positivity))
  rw [← pow_succ, ← pow_add]
  exact pow_le_pow_right₀ (by norm_num) (by omega)

/-- Aggregate one error per accepted box, with at most four offsets per level. -/
theorem log_boxes {ι : Type*} (I : Finset ι) (exactBox dyadic : ι → ℝ)
    (hc : I.card ≤ 4 * a.d)
    (h : ∀ i ∈ I, |dyadic i - exactBox i| ≤
      ((2 * a.K * (a.d + 6) : ℕ) : ℝ) * tol a.p) :
    |∑ i ∈ I, dyadic i - ∑ i ∈ I, exactBox i| ≤ a.logError := by
  rw [← Finset.sum_sub_distrib]
  apply le_trans (Finset.abs_sum_le_sum_abs _ I)
  apply le_trans (Finset.sum_le_sum h)
  rw [Finset.sum_const, nsmul_eq_mul]
  unfold logError logCoeff
  rw [← mul_assoc, ← Nat.cast_mul]
  apply mul_le_mul_of_nonneg_right _ (tol_nonneg _)
  apply Nat.cast_le.mpr
  rw [← mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hc)

theorem rounded_mass {m z rounded : ℝ}
    (hlo : tol (2 * a.d) ≤ m) (hhi : m ≤ 2 ^ (2 * a.d))
    (hz : |z - Real.log m| ≤ a.logError)
    (hr : |rounded - a.taylor z| ≤ tol (a.B + 1)) :
    |rounded - m| ≤ a.u / 16 * m := by
  have hm : 0 < m := lt_of_lt_of_le (by unfold tol; positivity) hlo
  have he : 2 ^ (2 * a.d) ≤ Real.exp ((2 * a.d : ℕ) : ℝ) := by
    rw [← mul_one ((2 * a.d : ℕ) : ℝ), Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp 1]) _
  have hl : |Real.log m| ≤ ((2 * a.d : ℕ) : ℝ) := by
    refine abs_le.mpr ⟨Real.exp_le_exp.mp ?_, Real.exp_le_exp.mp ?_⟩
    · rw [Real.exp_neg, Real.exp_log hm, ← one_div]
      exact (one_div_le_one_div_of_le (by positivity) he).trans hlo
    · rw [Real.exp_log hm]
      exact hhi.trans he
  have hzp : |z| ≤ a.p := by
    have h : 2 * a.d + 1 ≤ a.p := by unfold p; omega
    have hp : ((2 * a.d : ℕ) : ℝ) + 1 ≤ a.p := by exact_mod_cast h
    have ht := abs_add_le (z - Real.log m) (Real.log m)
    rw [sub_add_cancel] at ht
    linarith [a.log_small]
  apply a.relative_mass hlo _ (a.taylor_error hzp) hr
  rw [show Real.exp z - m = m * (Real.exp (z - Real.log m) - 1) by
    rw [Real.exp_sub, Real.exp_log hm]; field_simp, abs_mul, abs_of_pos hm, pow_succ, mul_assoc]
  have hs := Real.abs_exp_sub_one_le (hz.trans (by linarith [a.log_small]))
  exact mul_le_mul hhi (hs.trans (mul_le_mul_of_nonneg_left hz (by norm_num)))
    (abs_nonneg _) (by positivity)

/-- Prefix sums preserve the same relative error, even for the empty prefix. -/
theorem prefix_mass {ι : Type*} (I : Finset ι) (m rounded : ι → ℝ)
    (h : ∀ i ∈ I, |rounded i - m i| ≤ a.u / 16 * m i) :
    |∑ i ∈ I, rounded i - ∑ i ∈ I, m i| ≤ a.u / 16 * ∑ i ∈ I, m i := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum h)

/-! ## Word lengths and multiplicities -/

theorem depth : a.d + 1 ≤ a.D := by unfold D; omega
theorem width_bound : a.f ≤ a.D := by unfold D f; omega
theorem size_pos : 1 ≤ a.D := by have := a.depth; omega

private theorem round_up {x : ℕ} (hx : 0 < x) : 2 ^ ceilLog x ≤ 2 * x := by
  cases he : ceilLog x with
  | zero => simp; omega
  | succ n =>
    have hl : 2 ^ n < x := lt_of_not_ge fun h => by
      have := ceilLog_le_iff.mpr h
      omega
    rw [pow_succ]
    omega

theorem rounds_bound : a.rounds ≤ 32 * a.D := by
  have h := round_up (x := 4 * a.d + 4) (by omega)
  have := a.depth
  unfold rounds J
  omega

theorem launches_bound : a.launches ≤ 130 * a.D := by
  have := a.rounds_bound
  have := a.size_pos
  unfold launches
  omega

theorem C_bound : a.C ≤ 2068 * a.K * a.D ^ 2 := by
  have ht : 8 * a.rounds + 2 ≤ 258 * a.D := by
    have := a.rounds_bound
    have := a.size_pos
    omega
  have hd : a.d + 1 ≤ a.D := a.depth
  have hf : a.f ≤ a.D ^ 2 := a.width_bound.trans (by
    simpa only [pow_one] using Nat.pow_le_pow_right a.size_pos (show 1 ≤ 2 by decide))
  unfold C
  calc
    _ ≤ 8 * a.K * a.D * (258 * a.D) + 4 * a.K * a.D ^ 2 := by gcongr
    _ = _ := by ring

private theorem bits_bound {N k : ℕ} (h : N ≤ 4096 * a.K * a.D ^ k) :
    a.r + ceilLog (2 * N) ≤ 13 + (k + 2) * a.D := by
  have hk : a.K ≤ 2 ^ a.D :=
    Nat.le_trans (Nat.le_succ _) (ceilLog_le_iff.mp a.width_bound)
  have hd : a.D ≤ 2 ^ a.D := Nat.lt_two_pow_self.le
  have hc : ceilLog (2 * N) ≤ 13 + (k + 1) * a.D := by
    apply ceilLog_le_iff.mpr
    calc
      _ ≤ 2 * (4096 * a.K * a.D ^ k) := Nat.mul_le_mul_left _ h
      _ ≤ 2 * (4096 * 2 ^ a.D * (2 ^ a.D) ^ k) := by gcongr
      _ = 2 ^ (13 + (k + 1) * a.D) := by
        rw [add_mul, one_mul, Nat.mul_comm k, pow_add, pow_add, pow_mul]
        ring
  have hr : a.r ≤ a.D := by unfold D; omega
  rw [add_mul] at hc ⊢
  omega

theorem b_bound : a.b ≤ 17 * a.D := by
  have h := a.bits_bound (N := a.C) (k := 2)
    (a.C_bound.trans (by gcongr; norm_num))
  have := a.size_pos
  unfold b
  omega

theorem p_bound : a.p + 1 ≤ 48 * a.D := by
  have hw : width (2 * a.K) ≤ 1 + a.D := by
    have hk := ceilLog_le_iff.mp a.width_bound
    apply ceilLog_le_iff.mpr
    rw [pow_add, pow_one]
    omega
  have hd : width a.d ≤ a.D :=
    ceilLog_le_iff.mpr (a.depth.trans Nat.lt_two_pow_self.le)
  have := a.b_bound
  have := a.depth
  unfold p B
  omega

theorem S_bound : a.S ≤ 2376 * a.K * a.D ^ 3 := by
  have hb : a.b + 1 ≤ 18 * a.D := by have := a.b_bound; have := a.size_pos; omega
  have ht := a.launches_bound
  have hd := a.depth
  have hf : a.f ≤ a.D ^ 2 := a.width_bound.trans (by
    simpa only [pow_one] using Nat.pow_le_pow_right a.size_pos (show 1 ≤ 2 by decide))
  unfold S
  calc
    _ ≤ a.K * (18 * a.D) * (130 * a.D * a.D + 2 * a.D ^ 2) := by gcongr
    _ = _ := by ring

/-- Includes the extra bit for the projective half-angle approximation. -/
theorem s_bound : a.s + 1 ≤ 19 * a.D := by
  have h := a.bits_bound (N := a.S) (k := 3)
    (a.S_bound.trans (by gcongr; norm_num))
  have := a.size_pos
  unfold s
  omega

/-! ## Reversible word schedule

Costs below use units of a fixed template constant. For example, a
schoolbook multiplication on `W` bits is charged `W²` units and a swap
of two such records costs `W` units. The constants for the word routines,
the fixed number of passes, and the external single-qubit synthesizer
are left as parameters. These counts do not assert the existence of the
underlying gate templates.
-/

def W := (16 * a.p + 1) * (a.p + width (16 * a.p) + a.d + a.f + 4)
def R := a.B + 2 * a.d + a.f + 2

/-- The common denominator of the exponential polynomial fits in a word. -/
theorem denominator :
    (16 * a.p).factorial * 2 ^ (a.p * (16 * a.p)) < 2 ^ a.W := by
  let m := 16 * a.p
  have hm : m ≤ 2 ^ width m := Nat.le_trans (Nat.le_succ _) (ceilLog_cover _)
  calc
    _ ≤ (2 ^ width m) ^ m * 2 ^ (a.p * m) :=
      Nat.mul_le_mul_right _ ((Nat.factorial_le_pow m).trans (Nat.pow_le_pow_left hm _))
    _ = 2 ^ ((a.p + width m) * m) := by rw [← pow_mul, ← pow_add, add_mul, add_comm]
    _ < 2 ^ a.W := by
      apply pow_lt_pow_right₀ (by decide)
      change (a.p + width m) * m < (m + 1) * (a.p + width m + a.d + a.f + 4)
      nlinarith

theorem word_bound : a.W ≤ 1000000 * a.D ^ 2 := by
  have hz : width (16 * a.p) ≤ 16 * a.p :=
    ceilLog_le_iff.mpr Nat.lt_two_pow_self
  have hp := a.p_bound
  have hd := a.depth
  have hf := a.width_bound
  have h1 : 16 * a.p + 1 ≤ 768 * a.D := by omega
  have h2 : a.p + width (16 * a.p) + a.d + a.f + 4 ≤ 822 * a.D := by omega
  refine (Nat.mul_le_mul h1 h2).trans ?_
  rw [show 768 * a.D * (822 * a.D) = 631296 * a.D ^ 2 by ring]
  gcongr; norm_num

theorem record_bound : a.R ≤ 30 * a.D := by
  have := a.b_bound
  have := a.width_bound
  have := a.depth
  unfold R B
  omega

def momentGates := a.K * a.d * (a.p + 1) * (a.W ^ 2 + a.W * a.f)
def momentTape := a.K * a.d * (a.p + 1) * a.f * a.W + a.W ^ 2
def tables := a.K * (a.d + 1) * a.R
def lookup := a.K * (a.d + 1) * a.R * a.D ^ 2
def angles := a.K * a.R ^ 2
def routing := 2 * a.K * a.f ^ 3 * a.R
def booleanGates := a.momentGates + a.tables + a.routing + 2 * a.f * a.angles +
  a.launches * ((a.d + 1) * (a.lookup + a.angles) + a.K * a.R)
def synthGates := a.S * (2 * (a.s + 1) ^ 4 + 2)

/-- A conservative sum across stages, with reuse between serial
launches, lookup levels and rotation calls. No history of a synthesized
unitary is needed to invert it. -/
def tape := a.momentTape + a.tables + a.routing + a.lookup + a.angles + a.K * a.R

private theorem growth (j k : ℕ) (h : j ≤ k) : a.K * a.D ^ j ≤ a.K * a.D ^ k :=
  Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos h)

theorem boolean_bound : a.booleanGates ≤ 10^15 * a.K * a.D ^ 6 := by
  have hw := a.word_bound
  have hp := a.p_bound
  have hf := a.width_bound
  have hr := a.record_bound
  have hd := a.depth
  have hd' : a.d ≤ a.D := by omega
  have ht := a.launches_bound
  unfold booleanGates momentGates tables routing angles lookup
  calc
    _ ≤ a.K * a.D * (48 * a.D) * ((1000000 * a.D ^ 2) ^ 2 + (1000000 * a.D ^ 2) * a.D) +
          a.K * a.D * (30 * a.D) + 2 * a.K * a.D ^ 3 * (30 * a.D) +
          2 * a.D * (a.K * (30 * a.D) ^ 2) +
          130 * a.D * (a.D * (a.K * a.D * (30 * a.D) * a.D ^ 2 + a.K * (30 * a.D) ^ 2)
            + a.K * (30 * a.D)) := by gcongr
    _ ≤ _ := by
      linarith only [a.growth 2 6 (by decide), a.growth 3 6 (by decide),
        a.growth 4 6 (by decide), a.growth 5 6 (by decide), Nat.zero_le (a.K * a.D ^ 6)]

theorem synth_bound : a.synthGates ≤ 10^9 * a.K * a.D ^ 7 := by
  have hs := a.s_bound
  have hS := a.S_bound
  unfold synthGates
  calc
    _ ≤ 2376 * a.K * a.D ^ 3 * (2 * (19 * a.D) ^ 4 + 2) := by gcongr
    _ ≤ _ := by linarith only [a.growth 3 7 (by decide), Nat.zero_le (a.K * a.D ^ 7)]

theorem tape_bound : a.tape ≤ 10^13 * a.K * a.D ^ 5 := by
  have hw := a.word_bound
  have hp := a.p_bound
  have hf := a.width_bound
  have hr := a.record_bound
  have hd := a.depth
  have hd' : a.d ≤ a.D := by omega
  have hk : a.D ^ 4 ≤ a.K * a.D ^ 4 := by
    simpa only [one_mul] using Nat.mul_le_mul_right (a.D ^ 4) a.positive
  unfold tape momentTape tables routing lookup angles
  calc
    _ ≤ a.K * a.D * (48 * a.D) * a.D * (1000000 * a.D ^ 2) + (1000000 * a.D ^ 2)^2 +
          a.K * a.D * (30 * a.D) + 2 * a.K * a.D ^ 3 * (30 * a.D) +
          a.K * a.D * (30 * a.D) * a.D ^ 2 + a.K * (30 * a.D) ^ 2 + a.K * (30 * a.D) := by
      gcongr
    _ ≤ _ := by
      linarith only [hk, a.growth 1 5 (by decide), a.growth 2 5 (by decide),
        a.growth 4 5 (by decide), Nat.zero_le (a.K * a.D ^ 5)]

/-- Scale by the actual uniform constants for Boolean operations, the
synthesis length and scratch. -/
theorem resources (A L M : ℕ) :
    A * a.booleanGates + L * a.synthGates ≤ (A * 10^15 + L * 10^9) * a.K * a.D ^ 7 ∧
    M * a.tape ≤ (M * 10^13) * a.K * a.D ^ 5 := by
  constructor
  · have h : 10^15 * a.K * a.D ^ 6 ≤ 10^15 * a.K * a.D ^ 7 :=
      Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos (by decide))
    refine (Nat.add_le_add (Nat.mul_le_mul_left A (a.boolean_bound.trans h))
      (Nat.mul_le_mul_left L a.synth_bound)).trans ?_
    exact le_of_eq (by ring)
  · exact (Nat.mul_le_mul_left M a.tape_bound).trans (le_of_eq (by ring))

/-! ## Clean launch and physical synthesis estimates -/

variable {E : Type*} [NormedAddCommGroup E]

private theorem budget_cap {ss : List (Step E)} {m : ℕ} {e : ℝ} (h : ss.length ≤ m)
    (he : 0 ≤ e) (ht : ∀ z ∈ ss, z.tolerance ≤ e) : budget ss ≤ m * e :=
  (budget_le_of_tolerances ht).trans (mul_le_mul_of_nonneg_right (by exact_mod_cast h) he)

/-- The flag bound also dominates a tree rotation. The `3u/2` charge
is the separate error of the integer angle routine. -/
theorem launch_error {ops : List (Step E)} {x : E}
    (hlen : ops.length ≤ a.d + 1)
    (hangle : ∀ z ∈ ops, z.tolerance ≤ 6 * a.u + 3 * a.u / 2)
    (hvalid : Valid ops x) : dist (run ops x) (spec ops x) ≤ a.launchError * ‖x‖ := by
  have hu : 0 ≤ a.u := tol_nonneg _
  have h := budget_cap hlen (by positivity) hangle
  push_cast at h
  apply (forward hvalid).trans
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  unfold launchError
  linarith only [h, hu, mul_nonneg (Nat.cast_nonneg (α := ℝ) a.d) hu]

section Walk
open Amplification

variable {F H : Type*}
  [InnerProductSpace ℂ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℂ F] [CompleteSpace F]
  [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- Only the clean launches need approximation promises. The inverse
row launch is charged on the ideal image of the walk. -/
theorem particle {A B : E →ₗᵢ[ℂ] H} (U V : H ≃ₗᵢ[ℂ] H) (I : F →ₗᵢ[ℂ] H)
    (ha : ∀ x, dist (A x) (B x) ≤ a.launchError * ‖x‖)
    (hj : ∀ y, dist (U (I y)) (V (I y)) ≤ a.launchError * ‖y‖)
    (x : E) (y : F) (ideal : walk B (launch V I) x a.rounds = launch V I y) :
    dist (U.symm (walk A (launch U I) x a.rounds)) (I y) ≤ a.particleError * ‖x‖ := by
  have he : 0 ≤ a.launchError := mul_nonneg (by positivity) (tol_nonneg _)
  refine exterior_error (A := A) (B := B) (η := a.launchError) ?_ U V I ?_ x y _ ideal
  · refine ContinuousLinearMap.opNorm_le_bound _ he (fun z => ?_)
    simpa only [dist_eq_norm_sub] using ha z
  · refine ContinuousLinearMap.opNorm_le_bound _ he (fun z => ?_)
    simpa only [dist_eq_norm_sub] using hj z

end Walk

section Synthesis
variable [InnerProductSpace ℂ E]

/-- On control one, the global phase `P` can be any isometry commuting
with the flip. The assumption on `W` is the conjugation identity for
a half-angle rotation. -/
theorem controlled_on (X V W P : E ≃ₗᵢ[ℂ] E)
    (comm : ∀ z, X (P z) = P (X z))
    (flip : ∀ z, X (W.symm (X z)) = W z)
    (approx : ∀ z, dist (V z) (P (W z)) ≤ a.δ / 2 * ‖z‖) (x : E) :
    dist (X (V.symm (X (V x)))) (W (W x)) ≤ a.δ * ‖x‖ := by
  rw [← flip (W x), X.isometry.dist_eq, ← V.isometry.dist_eq,
    V.apply_symm_apply]
  apply (dist_triangle _ (X (P (W x))) _).trans
  rw [X.isometry.dist_eq, comm]
  have h := approx (W.symm (X (W x)))
  rw [W.apply_symm_apply, W.symm.norm_map, X.norm_map, W.norm_map, dist_comm] at h
  linarith only [h, approx x]

theorem controlled_off (V : E ≃ₗᵢ[ℂ] E) (x : E) : V.symm (V x) = x :=
  V.symm_apply_apply x

end Synthesis

/-- A separate physical synthesis hybrid avoids charging arithmetic
estimates on dirty intermediate signals. Only the scalar tolerances
may be regrouped, never the circuit steps themselves. -/
structure Bill (clean physical : List (Step E)) : Prop where
  rotations : physical.length ≤ a.S
  synthesized : ∀ z ∈ physical, z.tolerance ≤ a.δ
  group : ∃ particles wedges : List (Step E),
    clean.Perm (particles ++ wedges) ∧
    particles.length ≤ a.K ∧ (∀ z ∈ particles, z.tolerance ≤ a.particleError) ∧
    wedges.length ≤ 2 * a.K * a.f ∧ (∀ z ∈ wedges, z.tolerance ≤ 3 * a.u / 2)

theorem combined_budget {clean physical : List (Step E)} (h : a.Bill clean physical) :
    budget clean + budget physical ≤ tol a.r := by
  obtain ⟨ps, ws, he, hp, hp', hw, hw'⟩ := h.group
  have hu : 0 ≤ a.u := tol_nonneg _
  have heq : budget clean = budget ps + budget ws := by
    unfold budget
    rw [(he.map Step.tolerance).sum_eq, List.map_append, List.sum_append]
  rw [heq]
  apply le_trans _ a.total
  have hn : 0 ≤ a.particleError := by unfold particleError launchError; positivity
  exact add_le_add (add_le_add (budget_cap hp hn hp') (budget_cap hw (by positivity) hw'))
    (budget_cap h.rotations (tol_nonneg _) h.synthesized)

theorem accuracy {clean physical : List (Step E)} (h : a.Bill clean physical)
    {x : E} (hc : Valid clean x) (hp : Valid physical x)
    (link : spec physical x = run clean x) :
    dist (run physical x) (spec clean x) ≤ tol a.r * ‖x‖ ∧
    dist ((run physical).symm (spec clean x)) x ≤ tol a.r * ‖x‖ := by
  have hf : dist (run physical x) (spec clean x) ≤ tol a.r * ‖x‖ := by
    have hs := forward hp
    rw [link] at hs
    refine (dist_triangle _ (run clean x) _).trans ((add_le_add hs (forward hc)).trans ?_)
    rw [← add_mul, add_comm]
    exact mul_le_mul_of_nonneg_right (a.combined_budget h) (norm_nonneg _)
  exact ⟨hf, by rw [← (run physical).isometry.dist_eq, IsometryEquiv.apply_symm_apply,
    dist_comm]; exact hf⟩

theorem at_tolerance {ξ : ℝ} (hξ : 0 < ξ) (hr : a.r = bits ξ)
    {clean physical : List (Step E)} (h : a.Bill clean physical)
    {x : E} (hc : Valid clean x) (hp : Valid physical x) (link : spec physical x = run clean x) :
    dist (run physical x) (spec clean x) ≤ ξ * ‖x‖ ∧
    dist ((run physical).symm (spec clean x)) x ≤ ξ * ‖x‖ := by
  have he := a.accuracy h hc hp link
  have hle : tol a.r * ‖x‖ ≤ ξ * ‖x‖ :=
    mul_le_mul_of_nonneg_right (by rw [hr]; exact bits_sufficient hξ) (norm_nonneg _)
  exact ⟨he.1.trans hle, he.2.trans hle⟩

end Plan
end Fourier.FiniteExterior
