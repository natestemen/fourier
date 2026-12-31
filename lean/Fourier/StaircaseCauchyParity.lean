import Fourier.StaircaseCauchyPairReady

/-!
# Physical cost and clean action of the parity oracle

The same tags and address order serve horizontal and vertical cells.
All saved Boolean instructions, switches, requests and labels are
included in the bound. The action is an XOR on arbitrary targets, so
the identical word also erases the computed charges.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow

variable (a : Plan) (o : ℕ) (hd : 0 < a.d)

theorem size_mono : a.K ≤ a.K*a.D ∧ a.K*a.D ≤ a.K*a.D^3 := by
  refine ⟨Nat.le_mul_of_pos_right _ a.size_pos,Nat.mul_le_mul_left _ ?_⟩
  exact le_self_pow₀ a.size_pos (by decide)

theorem extra_bound : extra a ≤ 9*a.K*a.D := by
  have h := Nat.mul_le_mul_left a.K a.depth
  unfold extra width
  linarith only [h,a.positive,Nat.zero_le (a.K*a.d)]

theorem bits_bound : bits a ≤ 12*a.K*a.D := by
  unfold bits
  linarith only [Compact.bits_bound a,extra_bound a]

theorem aux_bound : Port.Phase.aux a ≤ 3*a.K := by
  unfold Port.Phase.aux
  have := a.positive
  omega

theorem pair_size : (pairJob a o hd).size ≤ 300*a.K*a.D^3 := by
  let q := Shared.height a
  have e : q+1 ≤ a.D := by unfold q Shared.height Plan.D Plan.f; omega
  have f : a.d+2 ≤ a.D := by unfold Plan.D; omega
  have scan : 50*2^q*(q+1)^2*(a.d+2) ≤ 200*a.K*a.D^3 := by
    have h : 2^q ≤ 4*a.K := (Shared.capacity a).2
    calc
      _ ≤ 50*(4*a.K)*a.D^2*a.D := by gcongr
      _ = _ := by ring
  have p : (Rows.sums a o hd).size ≤ (Rows.labels a o hd).size + 200*a.K*a.D^3 :=
    (Scan.price q a.d (Rows.labels a o hd).size).trans (Nat.add_le_add_left scan _)
  change (Rows.output a o hd).size ≤ _
  have u := Nat.mul_le_mul_left a.K a.depth
  obtain ⟨l,r⟩ := size_mono a
  linarith only [Rows.final_size a o hd,p,Rows.labels_price a o hd,u,l,r,a.positive]

theorem pair_reserve : (pairJob a o hd).size ≤ Compact.work a := by
  apply (pair_size a o hd).trans
  apply le_trans _ (Compact.reserve a)
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide))

def scratch := 300*a.K*a.D^3
def qubits := bits a + scratch a + Port.Phase.aux a

def word : Circuit (qubits a) :=
  Reversible.lower ((pairJob a o hd).program.oracle (pair_size a o hd) (pairJob a o hd).output)

theorem resource : qubits a ≤ 320*a.K*a.D^3 ∧
    (word a o hd).length ≤ 10000*a.K*a.D^3 := by
  obtain ⟨l,r⟩ := size_mono a
  have h := aux_bound a
  constructor
  · rw [qubits,scratch]
    linarith only [bits_bound a,h,l,r,Nat.zero_le a.K]
  · apply (Program.oracle_gates_le _ _ _).trans
    linarith only [pair_size a o hd,h,l,r,Nat.zero_le a.K]

variable {R S : YoungDiagram} (c : Compatible R S) {a} (w : (window c).Placement a)
    {o : ℕ} {T : Table a} (offset : w.offset = (o:ℝ)) (fit : Fits R S a.d o)
    (h : Covers R S T) (v : Bool) (hd : 0 < a.d)

include offset fit h in
theorem clean (y : Bits (Port.Phase.aux a)) :
    eval (word a o hd) (ket (layout (scratch a) (input c w v T) y)) =
      ket (layout (scratch a) (input c w v T) (fun i => y i ^^ Port.Phase.pair c v a i)) := by
  have e := Program.oracle_basis (pairJob a o hd).program (pair_size a o hd)
    (pairJob a o hd).output (input c w v T) y
  unfold Program.addAnswer at e
  rw [pair_ready c w offset fit h v hd] at e
  exact e

include offset fit h in
theorem write :
    eval (word a o hd) (ket (layout (scratch a) (input c w v T)
      (fun _ : Fin (Port.Phase.aux a) => false))) =
      ket (layout (scratch a) (input c w v T) (Port.Phase.pair c v a)) := by
  rw [clean c w offset fit h v hd]
  simp

include offset fit h in
theorem erase :
    eval (word a o hd) (ket (layout (scratch a) (input c w v T) (Port.Phase.pair c v a))) =
      ket (layout (scratch a) (input c w v T) (fun _ => false)) := by
  rw [clean c w offset fit h v hd]
  simp

end Cuts
end Fourier.Staircase.Cauchy
