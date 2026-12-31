import Fourier.StaircasePortListAction

/-!
# Cost of computing and then erasing the common refinement

The sort history may stay live until the last gate of the crossing.
Even this conservative allocation fits the same powers of D.
-/

noncomputable section
namespace Fourier.Staircase.Port.Lists
open CliffordT Cauchy Cauchy.Cuts

variable (a : FiniteExterior.Plan) (o : ℕ) (hd : 0 < a.d) (K : Synthesis.Routine)

include K in
theorem qubits : wires a o hd ≤ 10^32*a.K*a.D^5 := by
  have e : wires a o hd = Cross.wires a o hd + (Runs.job a).size + Runs.bits a := rfl
  rw [e]
  have le := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (show 3 ≤ 5 by decide))
  obtain ⟨x,y⟩ := Cuts.size_mono a
  linarith only [le,x,y,a.positive,Runs.tight a,Runs.bits_bound a,Cross.qubits a o hd K]

theorem length : (word a o hd K).length ≤ 10^40*(K.factor+1)*a.K*a.D^7 := by
  have e : (word a o hd K).length ≤ (Cross.word a o hd K).length +
      2*(30*(Runs.job a).size+Cuts.extra a) := by
    unfold word wires Cross.wires Plateau.wires Join.width bank saved extra
    exact Compact.Place.length _ _ _
  apply e.trans
  have le : a.K*a.D^3 ≤ (K.factor+1)*a.K*a.D^7 :=
    Nat.mul_le_mul (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))
      (Nat.pow_le_pow_right a.size_pos (by decide))
  obtain ⟨x,y⟩ := Cuts.size_mono a
  linarith only [le,x,y,a.positive,Runs.tight a,Cuts.extra_bound a,Cross.length a o hd K]

end Fourier.Staircase.Port.Lists
