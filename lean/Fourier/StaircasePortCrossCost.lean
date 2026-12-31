import Fourier.StaircasePortCross
import Fourier.StaircaseCauchyGeometry

/-!
# Simultaneous space and gate accounting for interval-controlled crossings

The saved Boolean computations stay live for the entire walk. We
charge for them in addition to the full internal workspace.
-/

noncomputable section
namespace Fourier.Staircase.Port.Cross
open CliffordT Cauchy

variable (a : FiniteExterior.Plan) (o : ℕ) (hd : 0 < a.d) (K : Synthesis.Routine)

theorem count :
    wires a o hd = Phase.wires a + (Cuts.geometryJob a o).size +
      (Cuts.pairJob a o hd).size + 1 + Cuts.extra a := by
  change Compact.work a + (Compact.bits a + Phase.aux a + Phase.spare a) +
    ((Cuts.geometryJob a o).size + (Cuts.pairJob a o hd).size + 1) + Cuts.extra a = _
  rw [Phase.wires,Phase.base,Compact.qubits]
  simp only [Nat.add_assoc]

include K in
theorem qubits : wires a o hd ≤ 10^31*a.K*a.D^5 := by
  rw [count]
  have le := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (show 3 ≤ 5 by decide))
  obtain ⟨x,y⟩ := Cuts.size_mono a
  linarith only [le,x,y,a.positive,Cuts.geometry_size a o,Cuts.pair_size a o hd,
    Cuts.extra_bound a,Phase.qubits a K]

theorem length : (word a o hd K).length ≤ 10^39*(K.factor+1)*a.K*a.D^7 := by
  have e : (word a o hd K).length ≤ (Phase.word a K).length +
      2*(30*((Cuts.geometryJob a o).size+(Cuts.pairJob a o hd).size+1) +
        (Compact.bits a+Phase.aux a+18*a.K)) := by
    unfold word Plateau.word wires Plateau.wires Join.width Phase.wires Phase.base Compact.qubits
    exact Join.budget (Cuts.geometryJob a o) (Cuts.pairJob a o hd) (Phase.spare a)
      (Plateau.pin a) (Compact.work a) (Phase.word a K)
  have le : a.K*a.D^3 ≤ (K.factor+1)*a.K*a.D^7 :=
    Nat.mul_le_mul (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))
      (Nat.pow_le_pow_right a.size_pos (by decide))
  obtain ⟨x,y⟩ := Cuts.size_mono a
  apply e.trans
  linarith only [le,x,y,a.positive,Compact.bits_bound a,Cuts.aux_bound a,Cuts.geometry_size a o,
    Cuts.pair_size a o hd,Phase.length a K]

end Fourier.Staircase.Port.Cross
