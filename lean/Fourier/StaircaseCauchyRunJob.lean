import Fourier.StaircaseCauchyRunTest

/-!
# Clean construction of the common profile from independent lists

No comparisons, row lengths at cross-diagram heights, or routing
addresses are supplied as advice. The layout includes both sorting
and cumulative-sum histories, and the same word erases the table.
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

def extract (a : Plan) : Fin (extra a) → Bool ⊕ Fin (bits a) ⊕ Fin (width a) :=
  Fin.append (fun _ : Fin 1 => .inr (.inl (marker a))) (fun i => .inr (.inr i))

def job (a : Plan) : Job (bits a) (extra a) := (emit a).addInputs.job (extract a)

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B) {o : ℕ} (fit : Fits R S a.d o)
    (v : Bool)

include ha hb fit in
theorem answer :
    (job a).program.answer (job a).output (input a v R S A B) =
      profile a v (common a v R S A B) := by
  funext j
  rw [job,Compact.Sheet.answer,Compact.Sheet.addInputs_read,emit_ok ha hb fit v]
  change Fin (1+width a) at j
  cases j using Fin.addCases <;> simp only [extract,profile,Fin.append_left,Fin.append_right,
    Sum.elim_inr,Sum.elim_inl,orientation]

include ha hb fit in
theorem ready :
    ∃ T : Table a, Covers R S T ∧
      (job a).program.answer (job a).output (input a v R S A B) = profile a v T :=
  ⟨_,profile_ok ha hb fit v,answer ha hb fit v⟩

variable (a)

theorem one_bound : one a ≤ 3*a.K*a.d := by
  have h := Nat.mul_le_mul_right a.d (Nat.sub_le a.K 1)
  have t := Nat.le_mul_of_pos_left a.d a.positive
  unfold one
  linarith only [h,t]

theorem bits_bound : bits a ≤ 7*a.K*a.D := by
  have h := Nat.mul_le_mul_left a.K a.depth
  unfold bits
  linarith only [one_bound a,h,a.positive,Nat.zero_le (a.K*a.d)]

theorem sort_bound : sortedEnd a ≤ 2+5*a.d+92*a.K*a.D^3 := by
  refine (Arithmetic.Frame.forward_gates _ _ (Shared.height a) _).trans (Nat.add_le_add_left ?_ _)
  have l := (Shared.capacity a).2
  have s : Shared.height a ≤ a.D := by have := Ends.stride a; omega
  have d : 5*a.d + 6*record a ≤ 23*a.D := by have := a.depth; unfold record; omega
  calc
    _ ≤ (4*a.K)*a.D^2*(23*a.D) := by gcongr
    _ = _ := by ring

theorem tight : (job a).size ≤ 200*a.K*a.D^3 := by
  change (emit a).size ≤ _
  have h := page_size a
  rw [scanEnd,Arithmetic.Frame.scan_size] at h
  have e := emit_size a
  unfold width at e
  have c := Nat.mul_le_mul_right a.d (Shared.capacity a).2
  have k := Nat.le_mul_of_pos_left a.d a.positive
  have u := Nat.mul_le_mul_left a.K a.depth
  obtain ⟨l,r⟩ := size_mono a
  linarith only [e,h,c,k,u,r,l,a.positive,sort_bound a]

theorem size : (job a).size ≤ 10^6*a.K*a.D^3 :=
  (tight a).trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide)))

theorem reserve : (job a).size ≤ Compact.work a :=
  (tight a).trans ((Nat.mul_le_mul_right _
    (Nat.mul_le_mul_right _ (by decide : 200 ≤ 10^7))).trans (Compact.reserve a))

def scratch := 200*a.K*a.D^3
def qubits := bits a + scratch a + extra a
def word : Circuit (qubits a) :=
  Reversible.lower ((job a).program.oracle (tight a) (job a).output)

theorem resource : qubits a ≤ 220*a.K*a.D^3 ∧ (word a).length ≤ 6100*a.K*a.D^3 := by
  obtain ⟨l,r⟩ := size_mono a
  constructor
  · rw [qubits,scratch]
    linarith only [bits_bound a,extra_bound a,r,l,Nat.zero_le a.K]
  · apply (Program.oracle_gates_le _ _ _).trans
    linarith only [tight a,extra_bound a,r,l,Nat.zero_le a.K]

variable {a}

include ha hb fit in
theorem clean (y : Bits (extra a)) :
    eval (word a) (ket (layout (scratch a) (input a v R S A B) y)) =
      ket (layout (scratch a) (input a v R S A B)
        (fun i => y i ^^ profile a v (common a v R S A B) i)) := by
  have e := Program.oracle_basis (job a).program (tight a) (job a).output (input a v R S A B) y
  unfold Program.addAnswer at e
  rw [answer ha hb fit v] at e
  exact e

include ha hb fit in
theorem write :
    eval (word a) (ket (layout (scratch a) (input a v R S A B)
      (fun _ : Fin (extra a) => false))) =
      ket (layout (scratch a) (input a v R S A B) (profile a v (common a v R S A B))) := by
  rw [clean ha hb fit v]
  simp

include ha hb fit in
theorem erase :
    eval (word a) (ket (layout (scratch a) (input a v R S A B)
      (profile a v (common a v R S A B)))) =
      ket (layout (scratch a) (input a v R S A B) (fun _ => false)) := by
  rw [clean ha hb fit v]
  simp

end Runs
end Cuts
end Fourier.Staircase.Cauchy
