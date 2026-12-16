import Fourier.FmmAcceptance
import Fourier.CordicSeries
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series

/-!
# An executable dyadic transduction constant

Use only rational arithmetic in the generator. Machin's formula and a
short sine series give an approximation whose error survives the factor
J. The final integer is common to every transduction in the circuit.
-/

namespace Fourier.Fmm.Public
open Real Filter FiniteExterior Layout CliffordT.Boolean.Arithmetic.Cordic

def sine (x : ℚ) (N : ℕ) : ℚ :=
  ∑ i ∈ Finset.range N, (-1:ℚ)^i * x^(2*i+1) / (Nat.factorial (2*i+1):ℚ)

def terms (p : Plan) := p.b + width p.J + 16

def raw (p : Plan) := (p.J:ℚ)*sine (machin (terms p)/(16*p.J+2)) (terms p)

def numerator (p : Plan) := ⌊raw p ^ 2 * (2:ℚ)^(p.b+9)⌋₊

noncomputable section

def dyadic (p : Plan) := (numerator p:ℝ) / 2^(p.b+9)

private def term (x : ℝ) (n : ℕ) := (-1:ℝ)^n * x^(2*n+1) / (Nat.factorial (2*n+1):ℝ)

private theorem term_bound {x : ℝ} (h : |x| ≤ 1/2) (n : ℕ) :
    |term x n| ≤ (1/2:ℝ)^(n+1) := by
  have hd : (1:ℝ) ≤ (Nat.factorial (2*n+1):ℝ) := by exact_mod_cast Nat.factorial_pos _
  rw [term,abs_div,abs_mul,abs_pow,abs_neg,abs_one,one_pow,one_mul,abs_pow,
    abs_of_nonneg (by positivity : (0:ℝ) ≤ (Nat.factorial (2*n+1):ℝ))]
  refine (div_le_self (by positivity) hd).trans ?_
  exact (pow_le_pow_left₀ (abs_nonneg x) h _).trans (pow_le_pow_of_le_one (by norm_num)
    (by norm_num) (by omega))

private theorem partial_bound {x : ℝ} (h : |x| ≤ 1/2) (N k : ℕ) (le : N ≤ k) :
    |(∑ n ∈ Finset.range N, term x n) - ∑ n ∈ Finset.range k, term x n| ≤
      (1/2:ℝ)^N - (1/2:ℝ)^k := by
  induction k, le using Nat.le_induction with
  | base => simp
  | succ k _ ih =>
    rw [Finset.sum_range_succ,← sub_sub]
    refine (abs_sub _ _).trans ((add_le_add ih (term_bound h k)).trans ?_)
    rw [pow_succ]
    linarith

theorem sine_error (x : ℚ) (h : |(x:ℝ)| ≤ 1/2) (N : ℕ) :
    |(sine x N:ℝ) - sin x| ≤ 1/2^N := by
  have e : (sine x N:ℝ) = ∑ n ∈ Finset.range N, term x n := by
    unfold sine term
    push_cast
    rfl
  rw [e]
  have ht : Tendsto (fun k => ∑ n ∈ Finset.range k, term x n) atTop (nhds (sin x)) :=
    (Real.hasSum_sin _).tendsto_sum_nat
  apply le_of_tendsto (tendsto_const_nhds.sub ht).abs
  filter_upwards [eventually_ge_atTop N] with k hk
  exact (partial_bound h N k hk).trans (by
    rw [div_pow,one_pow]
    exact sub_le_self _ (by positivity))

theorem raw_error (p : Plan) : |(raw p:ℝ) - scale p| ≤ tol (p.b+11) := by
  have hj : 1 ≤ (p.J:ℝ) := by exact_mod_cast J_one p
  have hN : 64 ≤ (2:ℝ)^terms p := by
    rw [show (64:ℝ) = 2^6 by norm_num]
    exact pow_le_pow_right₀ (by norm_num) (by unfold terms; omega)
  let q : ℚ := machin (terms p)/(16*p.J+2)
  have eq : (q:ℝ) = (machin (terms p):ℝ)/(16*p.J+2) := by unfold q; push_cast; rfl
  have hm := machin_error (terms p)
  have hm' : |(machin (terms p):ℝ) - π| ≤ 1 := hm.trans ((div_le_iff₀ (by positivity)).mpr
    (by linarith))
  have hq : |(q:ℝ)| ≤ 1/2 := by
    rw [eq,abs_div,abs_of_pos (by positivity : (0:ℝ) < 16*p.J+2),
      div_le_iff₀ (by positivity),abs_le]
    rw [abs_le] at hm'
    constructor <;> linarith [pi_pos,pi_bound]
  have hθ : |(q:ℝ)-angle p| ≤ 20/2^terms p := by
    rw [eq,angle_eq,←sub_div,abs_div,abs_of_pos (by positivity : (0:ℝ) < 16*p.J+2)]
    exact (div_le_self (abs_nonneg _) (by linarith)).trans hm
  have hs : |(sine q (terms p):ℝ) - sin (angle p)| ≤ 21/2^terms p :=
    (abs_sub_le _ (sin q) _).trans ((add_le_add (sine_error _ hq _)
      ((Real.abs_sin_sub_sin_le _ _).trans hθ)).trans (by ring_nf; exact le_rfl))
  have hw : (p.J:ℝ) ≤ 2^width p.J := by
    exact_mod_cast (Nat.le_succ _).trans (ceilLog_cover (p.J+1))
  change |(((p.J:ℚ)*sine q (terms p):ℚ):ℝ) - (p.J:ℝ)*sin (angle p)| ≤ _
  rw [Rat.cast_mul,Rat.cast_natCast,←mul_sub,abs_mul,abs_of_pos (J_pos p)]
  apply (mul_le_mul hw hs (abs_nonneg _) (by positivity)).trans
  unfold terms tol
  rw [pow_add,pow_add,pow_add (2:ℝ) p.b 11]
  field_simp
  norm_num

theorem squared (p : Plan) : |(raw p:ℝ)^2 - scale p ^ 2| ≤ tol (p.b+9) := by
  have he := raw_error p
  have hc : tol (p.b+11) ≤ 1 := by unfold tol; exact div_le_self zero_le_one (one_le_pow₀ (by norm_num))
  have hs : |(raw p:ℝ) + scale p| ≤ 4 := by
    rw [abs_le] at he ⊢
    have := scale_bounds p
    constructor <;> linarith
  rw [sq_sub_sq,abs_mul]
  apply (mul_le_mul hs he (abs_nonneg _) (by norm_num)).trans
  unfold tol
  rw [pow_add,pow_add]
  exact le_of_eq (by ring)

theorem rounded (p : Plan) : |dyadic p - (raw p:ℝ)^2| ≤ tol (p.b+9) := by
  have lo : (numerator p:ℝ) ≤ (raw p:ℝ)^2 * 2^(p.b+9) := by
    unfold numerator
    exact_mod_cast Nat.floor_le (by positivity : 0 ≤ raw p ^ 2 * (2:ℚ)^(p.b+9))
  have hi : (raw p:ℝ)^2 * 2^(p.b+9) < (numerator p:ℝ) + 1 := by
    unfold numerator
    exact_mod_cast Nat.lt_floor_add_one (raw p ^ (2:ℕ) * (2:ℚ)^(p.b+9))
  rw [dyadic,tol,abs_le]
  constructor <;> field_simp <;> linarith

theorem accuracy (p : Plan) : |dyadic p - scale p ^ 2| ≤ tol (p.b+8) := by
  apply (abs_sub_le _ ((raw p:ℝ)^2) _).trans
  apply (add_le_add (rounded p) (squared p)).trans
  unfold tol
  rw [pow_add,pow_add]
  exact le_of_eq (by ring)

theorem relative (p : Plan) : ExteriorAngles.Rel p.u (scale p ^ 2) (dyadic p) :=
  ExteriorAngles.public_factor p (scale_bounds _).1 (accuracy p)

theorem fits (p : Plan) : numerator p < 2^(p.b+9) := by
  have he := (relative p).interval.2
  have h : dyadic p < 1 := by
    apply he.trans_lt
    have se : scale p ^ 2 ≤ (5/24:ℝ)^2 := pow_le_pow_left₀
      (le_trans (by norm_num) (scale_bounds p).1) (scale_bounds p).2 _
    nlinarith only [se, mul_le_mul_of_nonneg_right p.unit_small (sq_nonneg (scale p))]
  rw [dyadic,div_lt_one (by positivity)] at h
  exact_mod_cast h

end
end Fourier.Fmm.Public
