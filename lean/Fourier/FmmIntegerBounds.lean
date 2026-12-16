import Fourier.FmmIntegerWidth

/-!
# Word widths on the actual signed cloud

These bounds apply to shared moments, the three rational series, their
combination before the single logarithm rounding, signed partial log
sums, and the final exponential polynomial. Coverage is uniform in the
two node counts, the offset, the queried point and the sign.
-/

namespace Fourier.Fmm.Integer
open FiniteExterior Finset Layout

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem W_pos (a : Plan) : 1 ≤ a.W :=
  le_trans (by unfold base; omega) (base_le a)

theorem moment_partial (b : Band a.d) (r : ℕ) (hr : r ≤ a.p) (I : Finset (X ⊕ Y)) :
    Fits a.W (∑ i ∈ I, Evaluator.charge i * b.localOffset (Evaluator.point S.x S.y i) ^ r) := by
  have hc : I.card ≤ 2^base a := by
    apply (card_le_univ _).trans
    rw [Fintype.card_sum]
    have hk : a.K ≤ 2^a.f := (Nat.le_succ _).trans (ceilLog_cover _)
    have h : Fintype.card X + Fintype.card Y ≤ 2^(a.f+1) := by
      rw [pow_succ]
      have := S.card
      have := S.cap
      omega
    exact h.trans (Nat.pow_le_pow_right (by decide) (by unfold base; omega))
  have hoff (y : ℕ) : Fits (base a) (b.localOffset y) := by
    have h : (b.localOffset y).natAbs < b.scale := by
      have hh := b.offset_bound y
      rw [← Int.natCast_natAbs] at hh
      exact_mod_cast hh
    exact h.le.trans (Nat.pow_le_pow_right (by decide) (by have := b.1.isLt; unfold base; omega))
  apply Fits.mono (w := base a+(0+base a*r))
  · refine Fits.sum _ _ hc fun i _ => Fits.mul ?_ ((hoff _).pow _)
    cases i <;> simp [Fits,Evaluator.charge]
  · rw [W_eq]
    nlinarith [Nat.mul_le_mul_left (base a) hr]

theorem moment_bound (b : Band a.d) (z : ℕ) :
    ∀ r ≤ a.p, Fits a.W (Evaluator.moment S.x S.y a b z r) :=
  fun r hr => moment_partial S b r hr _

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem geometry (b : Band a.d) (z : ℕ) :
    Fits (base a) (b.center z) ∧
    Fits (base a) (|b.center z| - 2^b.bin z) ∧ Fits (base a) (|b.center z| + 2^b.bin z) ∧
    Fits a.W ((b.bin z:ℤ) - 1) := by
  have hc := (b.center_nat z).2
  have hb := b.bin_le z
  have hl := b.bin_pos z
  have h1 : 2^(b.bin z) ≤ (2:ℕ)^(a.d+3) :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have h2 : 2^(a.d+3)*2 ≤ (2:ℕ)^(base a) := by
    rw [←pow_succ]
    exact Nat.pow_le_pow_right (by decide) (by unfold base; omega)
  have h3 : a.d+2 ≤ 2^a.W := by
    have hw := base_le a
    unfold base at hw
    exact le_trans (by omega) (Nat.lt_two_pow_self (n := a.W)).le
  have h4 : (2^(b.bin z):ℤ) ≤ ((2^(a.d+3):ℕ):ℤ) := by exact_mod_cast h1
  have h5 : (0:ℤ) ≤ 2^b.bin z := by positivity
  unfold Fits
  rw [←Int.natCast_natAbs]
  omega

omit [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y] in
theorem center_bound (b : Band a.d) (z : ℕ) :
    Safe (8*a.W) (center a.p (b.bin z) (b.center z)) := by
  have hc := geometry b z
  have hi : 3 ≤ (2:ℕ)^base a :=
    (show 3 ≤ (2:ℕ)^2 by decide).trans (Nat.pow_le_pow_right (by decide) (by unfold base; omega))
  have h1 : Fits (base a) 1 := by unfold Fits; norm_num; exact le_trans (by decide) hi
  have h3 : Fits (base a) 3 := hi
  exact (((safe_odd a h1 h3 (by decide)).times hc.2.2.2).plus
    (safe_odd a hc.2.1 hc.2.2.1 (by positivity))).mono (by have := W_pos a; omega)

theorem box_bound (b : Band a.d) (z : ℕ) : Safe (14*a.W) (boxSeries S.x S.y a b z) := by
  have hm := moment_bound S b z
  have hc := (center_bound b z).times (hm 0 (Nat.zero_le _))
  have hp := safe_powers a (geometry b z).1 (center_ne _ _ _) _ hm
  have hn : Fits a.W (-1) := by simp [Fits]; exact Nat.one_le_pow _ _ (by decide)
  exact (hc.plus (hp.times hn)).mono (by have := W_pos a; omega)

theorem log_bound (b : Band a.d) (z : ℕ) : Fits (15*a.W) (logWord S.x S.y a b z) := by
  have hb := base_le a
  unfold base at hb
  exact ((box_bound S b z).units a.p).mono (by omega)

theorem log_partial (z : ℕ) (I : Finset (Band a.d)) :
    Fits (16*a.W) (∑ b ∈ I, logWord S.x S.y a b z) := by
  rw [show 16*a.W = a.W + 15*a.W by omega]
  refine Fits.sum _ _ ?_ fun b _ => log_bound S b z
  apply (card_le_univ _).trans
  rw [card_bands]
  have h : 4*a.d ≤ 2^(a.d+2) := by
    rw [pow_add]
    have : a.d < 2^a.d := Nat.lt_two_pow_self
    omega
  have hb := base_le a
  unfold base at hb
  exact h.trans (Nat.pow_le_pow_right (by decide) (by omega))

end Fourier.Fmm.Integer
