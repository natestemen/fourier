import Fourier.FmmIntegerBounds

/-!
# The final exponential receives a small signed argument

The bound is on the literal scaled integer accumulated by the evaluator.
It allows all powers in its Taylor polynomial to use the common word
envelope. No assumption on numerical cancellation is needed.
-/

namespace Fourier.Fmm.Integer
open FiniteExterior Finset Layout Real

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

theorem log_approximation (z : ℕ) (s : ℤ) :
    (totalLog S.x S.y a z s:ℝ) / 2^a.p =
      s * ∑ b : Band a.d, (S.cloud.boxData z b).approxLog := by
  have e := congrArg (fun q : ℚ => (q:ℝ)) (totalLog_eq S.x S.y a z s)
  simpa only [Rat.cast_div,Rat.cast_intCast,Rat.cast_pow,Rat.cast_ofNat,Rat.cast_mul,
    Rat.cast_sum,Evaluator.cast_box] using e

theorem log_error (z : ℕ) (hz : z < 2^a.d) (s : ℤ) (hs : |(s:ℝ)| = 1) :
    |(totalLog S.x S.y a z s:ℝ) / 2^a.p - s*S.cloud.potential z| ≤ a.logError := by
  rw [log_approximation,←S.cloud.sum_exact z hz,←mul_sub,abs_mul,hs,one_mul]
  exact a.log_boxes univ _ _ (by rw [card_univ,card_bands])
    (fun i _ => (S.cloud.boxData z i).error)

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem total_bound {v : ℝ} {x : ℤ} (lo : tol (2*a.d) ≤ v) (hi : v ≤ 2^(2*a.d))
    (he : |(x:ℝ)/2^a.p - Real.log v| ≤ a.logError) : Fits (base a) x := by
  have hp : 0 < v := lt_of_lt_of_le (by unfold tol; positivity) lo
  have hexp : 2^(2*a.d) ≤ Real.exp ((2*a.d:ℕ):ℝ) := by
    rw [← mul_one ((2*a.d:ℕ):ℝ),Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp 1]) _
  have hlog : |Real.log v| ≤ ((2*a.d:ℕ):ℝ) := by
    refine abs_le.mpr ⟨Real.exp_le_exp.mp ?_,Real.exp_le_exp.mp ?_⟩
    · rw [Real.exp_neg,Real.exp_log hp,←one_div]
      exact (one_div_le_one_div_of_le (by positivity) hexp).trans lo
    · rw [Real.exp_log hp]
      exact hi.trans hexp
  have small : |(x:ℝ)/2^a.p| ≤ a.p := by
    have ht : ((2*a.d:ℕ):ℝ) + 1 ≤ a.p := by
      exact_mod_cast (show 2*a.d+1 ≤ a.p by unfold Plan.p; omega)
    have hu := abs_add_le ((x:ℝ)/2^a.p - Real.log v) (Real.log v)
    rw [sub_add_cancel] at hu
    linarith [a.log_small]
  rw [abs_div,abs_of_pos (by positivity : (0:ℝ) < 2^a.p),div_le_iff₀ (by positivity),
      ←Int.cast_abs,←Int.natCast_natAbs,Int.cast_natCast] at small
  have hx : x.natAbs ≤ a.p*2^a.p := by exact_mod_cast small
  have h : a.p ≤ 2^width (16*a.p) :=
    (show a.p ≤ 16*a.p+1 by omega).trans (ceilLog_cover _)
  apply hx.trans
  apply (Nat.mul_le_mul_right _ h).trans
  rw [←pow_add]
  exact Nat.pow_le_pow_right (by decide) (by unfold base; omega)

theorem total_row (i : X) : Fits (base a) (totalLog S.x S.y a (S.x i) 1) := by
  apply total_bound (S.row_range i).1 (S.row_range i).2
  rw [S.log_row]
  simpa using log_error S _ (S.x_grid i) 1 (by norm_num)

theorem total_col (j : Y) : Fits (base a) (totalLog S.x S.y a (S.y j) (-1)) := by
  apply total_bound (S.col_range (some j)).1 (S.col_range (some j)).2
  change |(totalLog S.x S.y a (S.y j) (-1):ℝ)/2^a.p - Real.log (S.b j ^ 2)| ≤ _
  rw [S.log_col]
  simpa using log_error S _ (S.y_grid j) (-1) (by norm_num)

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem final_range {x : ℤ} (hx : Fits (base a) x) :
    Safe (3*a.W) (exponential a.p x) ∧ Fits (6*a.W) (round a.B (exponential a.p x)) := by
  have h := safe_exponential a hx
  have hb : a.B+1 ≤ a.W := by
    have t := base_le a
    unfold base Plan.p at t
    omega
  have ht : Safe a.W ⟨1,2^(a.B+1),by positivity⟩ :=
    ⟨by simp [Fits]; exact Nat.one_le_pow _ _ (by decide),Nat.pow_le_pow_right (by decide) hb⟩
  exact ⟨h,((h.plus ht).units a.B).mono (by omega)⟩

theorem row_final (i : X) :
    let x := totalLog S.x S.y a (S.x i) 1
    Safe (3*a.W) (exponential a.p x) ∧ Fits (6*a.W) (round a.B (exponential a.p x)) :=
  final_range (total_row S i)

theorem col_final (j : Y) :
    let x := totalLog S.x S.y a (S.y j) (-1)
    Safe (3*a.W) (exponential a.p x) ∧ Fits (6*a.W) (round a.B (exponential a.p x)) :=
  final_range (total_col S j)

end Fourier.Fmm.Integer
