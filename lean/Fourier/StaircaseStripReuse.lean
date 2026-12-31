import Fourier.StaircaseStripSample

/-!
# Reusing the lookup tape for the register updates

A lower bound on the allocated tape avoids any extra workspace for
packing, applying the signs, and decrementing every upper endpoint.
-/

namespace Fourier.Staircase.Peel.Sample
open CliffordT.Boolean.Arithmetic Fmm Fmm.Shared FiniteExterior

private theorem reserved (k d w j : ℕ) : k+j*(10*d+3) ≤ Scan.finish k d w j := by
  induction j with
  | zero => simp [Scan.finish]
  | succ j ih =>
    rw [Scan.finish,Deposit.endAt,Deposit.e₃,Nat.succ_mul]
    have e : Scan.finish k d w j+5*d+5*d+2+1 ≤ Deposit.e₂ (Scan.finish k d w j) d w :=
      extent_ge _ _ _
    omega

theorem available (a : Plan) :
    2*a.K*(10*(a.d+1)+3) ≤ work a := by
  have l : 2*a.K*(10*(a.d+1)+3) ≤ Lookup.size₁ (plan a) (height (plan a)) := by
    unfold Lookup.size₁ Scan.last
    rw [List.length_finRange]
    apply le_trans _ (reserved _ _ _ _)
    rw [zero_add]
    exact Nat.mul_le_mul_right _ (capacity (plan a)).1
  have h : 2*a.K*(10*(a.d+1)+3) ≤ size a := l.trans Lookup.ge₂
  unfold work Fmm.Tree.Lookup.work
  rw [Cordic.tape_size]
  omega

theorem shared (a : Plan) :
    2*(10*(a.d+1)+3) ≤ work a :=
  (Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_right 2 a.positive)).trans (available a)

end Fourier.Staircase.Peel.Sample
