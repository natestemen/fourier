import Fourier.StaircaseStripDevice
import Fourier.BatchRates

/-!
# Gate, wire, and error budget of one endpoint sample

The table is built once for the entire coordinate. The two linear
scans at each of its bits are charged separately from the table.
-/

namespace Fourier.Staircase.Peel.Device
open CliffordT CliffordT.Synthesis Fmm Fmm.Shared Fmm.Integer FiniteExterior
open Exterior.Batch

variable (a : Plan) (K : Routine)

private theorem grow (j k : ℕ) (e : j ≤ k) : a.K*a.D^j ≤ a.K*a.D^k :=
  Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos e)

private theorem scan :
    Lookup.size a (height a) ≤ 10^6*a.K*a.D^2 := by
  have e : a.R+a.d+1 ≤ 31*a.D := by have := a.depth; have := a.record_bound; omega
  apply (Lookup.price _ _).trans
  have h := Nat.mul_le_mul (capacity a).2 (Nat.mul_le_mul_left 32 (Nat.pow_le_pow_left e 2))
  linarith only [h,Nat.zero_le (a.K*a.D^2)]

private theorem per_level :
    Tree.Lookup.levelPrice a K (Lookup.size a (height a)) ≤
      10^11*(K.factor+1)*a.K*a.D^5 := by
  have w : a.R ≤ 200*a.D := by have := a.record_bound; omega
  have e := Nat.mul_le_mul_left a.K (Ratio.rotations a K w)
  have h := Nat.le_mul_of_pos_left (Ratio.price a K a.R) a.positive
  unfold Tree.Lookup.levelPrice
  unfold Ratio.price at e h
  linarith only [e,h,scan a,grow a 2 5 (by decide),Nat.zero_le (K.factor*a.K*a.D^5),
    Nat.zero_le (a.K*a.D^5)]

private theorem tape :
    Tree.Lookup.work a (Lookup.size a (height a)) ≤ 10^9*a.K*a.D^2 := by
  apply Tree.Lookup.workspace.trans
  have w : a.R ≤ 200*a.D := by have := a.record_bound; omega
  have e := (Ratio.arithmetic a w).trans (Nat.le_mul_of_pos_left _ a.positive)
  linarith only [e,scan a,Nat.zero_le (a.K*a.D^2)]

theorem gates (b : ℕ) : (word a b K).length ≤
    10^25*(K.factor+1)*a.K*(plan a).D^6 := by
  apply (price K a b).trans
  suffices ∀ p : Plan, 2 * (10^24*p.K*p.D^6) +
      p.d * Tree.Lookup.levelPrice p K (Lookup.size p (height p)) ≤
      10^25*(K.factor+1)*p.K*p.D^6 from this (plan a)
  intro p
  have t := Nat.mul_le_mul (Nat.le_of_lt p.depth) (per_level p K)
  linarith only [t,Nat.zero_le (K.factor*p.K*p.D^6),Nat.zero_le (p.K*p.D^6)]

theorem space (b : ℕ) : wires a b ≤ b + 10^22*a.K*(plan a).D^5 := by
  suffices ∀ p : Plan, b+Physical.wires p+p.d+
      Tree.Lookup.work p (Lookup.size p (height p))+1 ≤ b + 10^22*p.K*p.D^5 from this (plan a)
  intro p
  have h : p.d+1 ≤ p.K*p.D^5 := p.depth.trans
    ((Nat.le_self_pow (by decide : 5 ≠ 0) p.D).trans (Nat.le_mul_of_pos_left _ p.positive))
  linarith only [Physical.space p,tape p,h,grow p 2 5 (by decide),Nat.zero_le (p.K*p.D^5)]

theorem precision : error a ≤ tol a.r := by
  suffices ∀ p : Plan, (p.d:ℝ)*Fmm.Gate.allowance p ≤ tol p.r from this (plan a)
  intro p
  have small : 8*p.d ≤ p.C := by
    have h : p.d ≤ p.K*(p.d+1) := Nat.le_succ_of_le (Nat.le_mul_of_pos_left _ p.positive) |>.trans
      (by rw [Nat.mul_add]; have := p.positive; omega)
    have e := Nat.le_mul_of_pos_right (8*p.K*(p.d+1)) (show 0 < 8*p.rounds+2 by omega)
    unfold Plan.C
    linarith only [h,e,Nat.zero_le (4*p.K*p.f)]
  have synth : p.d*(p.b+1) ≤ p.S := by
    have e := p.slots (calls := 1) (levels := p.d) (wedge := 0)
      (by omega) (by omega) (by omega) (le_refl _)
    exact le_trans (Nat.mul_le_mul_right _ (by simpa using
      (Nat.le_mul_of_pos_left p.d p.positive))) e
  have h : 8*(p.d:ℝ) ≤ p.C := by exact_mod_cast small
  have g : (p.d:ℝ)*(p.b+1) ≤ p.S := by exact_mod_cast synth
  have u : 0 ≤ p.u := tol_nonneg _
  have v : 0 ≤ p.δ := tol_nonneg _
  unfold Fmm.Gate.allowance
  linarith only [(mul_le_mul_of_nonneg_right h u).trans p.arithmetic,
    (mul_le_mul_of_nonneg_right g v).trans p.synthesis,mul_nonneg (Nat.cast_nonneg p.d) u]

end Fourier.Staircase.Peel.Device
