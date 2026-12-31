import Fourier.StaircaseCauchyMoveJob

/-!
# Circuit cost of one canonical update, including cleanup

The input is an old run cache and signed boundary records. Outputs
are XOR targets. All comparator flags, all scan words and both data
arrays are included in the tape price.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move

variable (a : Plan) (hd : 0 < a.d)

theorem sort_price :
    2^depth a * depth a^2 * (5*a.d + 6*(a.d+a.d)) ≤ 136*a.K*a.D^3 := by
  have h : 2^depth a ≤ 8*a.K := (capacity a).2
  have d : depth a ≤ a.D := Ends.stride a
  have w : 5*a.d + 6*(a.d+a.d) ≤ 17*a.D := by have := a.depth; omega
  calc
    _ ≤ (8*a.K)*a.D^2*(17*a.D) := by gcongr
    _ = _ := by ring

theorem stage_price : (stage a hd).size ≤ 500*a.K*a.D^3 := by
  have s : cost a ≤ scratch a + 136*a.K*a.D^3 :=
    (Arithmetic.Frame.forward_gates _ _ (depth a) _).trans (Nat.add_le_add_left (sort_price a) _)
  have t := stage_cost a hd
  rw [endAt,Arithmetic.Frame.scan_size] at t
  have b := (capacity a).2
  have d : a.d ≤ a.D := by have := a.depth; omega
  have e : 9*a.d+6 ≤ 15*a.D := by have := a.depth; omega
  have g := Nat.mul_le_mul (Nat.mul_le_mul b (Nat.mul_le_mul_left 2 d)) e
  have f := Nat.mul_le_mul b d
  have k := Nat.le_mul_of_pos_left a.D a.positive
  have sq := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 2 ≤ 3))
  obtain ⟨l,r⟩ := size_mono a
  unfold scratch at s
  linarith only [s,t,g,f,k,sq,l,r,d,a.positive]

theorem size : (job a hd).size ≤ 650*a.K*a.D^3 := by
  change last a hd ≤ _
  apply (Arithmetic.Frame.forward_gates _ _ _ _).trans
  linarith only [stage_price a hd,sort_price a,Nat.zero_le (a.K*a.D^3)]

theorem input_size : bits a ≤ 10*a.K*a.D := by
  have h := Runs.one_bound a
  have k := Nat.le_mul_of_pos_left a.d a.positive
  have p := Nat.mul_le_mul_left a.K a.depth
  rw [bits,show one (patch a) = a.d + 2*a.K*(2*a.d) from rfl]
  linarith only [h,k,p,Nat.zero_le a.K,Nat.zero_le (a.K*a.d)]

theorem output_size : one a ≤ 3*a.K*a.D :=
  (Runs.one_bound a).trans (Nat.mul_le_mul_left _ (by have := a.depth; omega))

def space (a : Plan) := 650*a.K*a.D^3
def qubits (a : Plan) := bits a + space a + one a

def circuit : Circuit (qubits a) :=
  Reversible.lower ((job a hd).program.oracle (size a hd) (job a hd).output)

theorem resource : qubits a ≤ 670*a.K*a.D^3 ∧
    (circuit a hd).length ≤ 20000*a.K*a.D^3 := by
  obtain ⟨l,r⟩ := size_mono a
  constructor
  · rw [qubits,space]
    linarith only [input_size a,output_size a,l,r,Nat.zero_le a.K]
  · apply (Program.oracle_gates_le _ _ _).trans
    linarith only [size a hd,output_size a,l,r,Nat.zero_le a.K]

variable {a} {D E : YoungDiagram} {A B : ListAt a} {P : Changes a} {inc : ℕ}
    (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])
    (cap : Nat.sqrt (2*E.card) ≤ a.K-1) (hB : Normal E B)

set_option maxHeartbeats 1800000 in
include ha hp small endFit incFit area cap hB in
theorem clean (y : Bits (one a)) :
    eval (circuit a hd) (ket (layout (space a) (input a D A inc P) y)) =
      ket (layout (space a) (input a D A inc P) (fun i => y i ^^ code a E B i)) := by
  have eq := Program.oracle_basis (job a hd).program (size a hd) (job a hd).output
    (input a D A inc P) y
  unfold Program.addAnswer at eq
  rw [update hd ha hp small endFit incFit area cap hB] at eq
  unfold circuit
  exact eq

include ha hp small endFit incFit area cap hB in
theorem write :
    eval (circuit a hd) (ket (layout (space a) (input a D A inc P) (fun _ : Fin (one a) => false))) =
      ket (layout (space a) (input a D A inc P) (code a E B)) := by
  rw [clean hd ha hp small endFit incFit area cap hB]
  simp

include ha hp small endFit incFit area cap hB in
theorem erase :
    eval (circuit a hd) (ket (layout (space a) (input a D A inc P) (code a E B))) =
      ket (layout (space a) (input a D A inc P) (fun _ : Fin (one a) => false)) := by
  rw [clean hd ha hp small endFit incFit area cap hB]
  simp

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
