import Fourier.StaircaseCauchyGeometryJob

/-!
# Clean register preparation from the common row profile

One associative lookup, a fixed number of full-word ripples per
record, and two forward sorts are sufficient. Every Boolean
instruction adds a scratch qubit. The output width is charged for
the XOR and the same circuit erases all output words on a second use.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow

variable (a : Plan) (o : ℕ)

namespace Ends

theorem stride : Shared.height a + 1 ≤ a.D := by
  unfold Shared.height Plan.D Plan.f
  omega

theorem lookup_size : cells a ≤ 2 + 600*a.K*a.D^3 := by
  refine (Gather.Bank.price (Shared.height a) a.d (a.d+a.d) 2).trans (Nat.add_le_add_left ?_ 2)
  have h := (Shared.capacity a).2
  have h' := stride a
  have d : a.d + (a.d+a.d) + 1 ≤ 3*a.D := by have := a.depth; omega
  calc
    _ ≤ 50*(4*a.K)*a.D^2*(3*a.D) := by gcongr
    _ = _ := by ring

theorem sorting (p : Sort.Page a) (b : Bool) :
    (Sort.applyTo p b).size ≤ p.size + 44*a.K*a.D^3 := by
  refine (Sort.price p b).trans (Nat.add_le_add_left ?_ _)
  have h := (Shared.capacity a).2
  have h' : Shared.height a ≤ a.D := by have := stride a; omega
  have d : 5*(a.d+1)+6*(a.d+1) ≤ 11*a.D := by have := a.depth; omega
  calc
    _ ≤ (4*a.K)*a.D^2*(11*a.D) := by gcongr
    _ = _ := by ring

theorem raw_size : (raw a o).size ≤ 1000*a.K*a.D^3 := by
  have h := charge a o
  have w := work a o
  unfold field_count at h
  unfold count at w
  have k := Nat.mul_le_mul (Shared.capacity a).2 a.depth
  obtain ⟨l,r⟩ := size_mono a
  linarith only [h,w,k,l,r,lookup_size a,a.positive,Nat.zero_le (2^Shared.height a)]

theorem result_bound : (result a o).size ≤ 1100*a.K*a.D^3 := by
  have s := sorting a (raw a o) false
  have t : (Sort.both a o).size ≤ (Sort.applyTo (raw a o) false).size + 44*a.K*a.D^3 :=
    sorting a _ true
  have u := Nat.mul_le_mul_left a.K a.depth
  have v := Nat.mul_le_mul_left a.K a.width_bound
  obtain ⟨l,r⟩ := size_mono a
  linarith only [s,t,u,v,l,r,raw_size a o,pack_size a o,result_size a o,Nat.zero_le a.K]

end Ends

theorem geometry_size : (geometryJob a o).size ≤ 10^6*a.K*a.D^3 :=
  (Ends.result_bound a o).trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide)))

theorem geometry_reserve : (geometryJob a o).size ≤ Compact.work a :=
  (geometry_size a o).trans ((Nat.mul_le_mul_right _
    (Nat.mul_le_mul_right _ (by decide : 10^6 ≤ 10^7))).trans (Compact.reserve a))

def geometryScratch := 1100*a.K*a.D^3
def geometryQubits := extra a + geometryScratch a + Compact.bits a

def geometryWord : Circuit (geometryQubits a) :=
  Reversible.lower ((geometryJob a o).program.oracle (Ends.result_bound a o)
    (geometryJob a o).output)

theorem geometry_resource : geometryQubits a ≤ 1120*a.K*a.D^3 ∧
    (geometryWord a o).length ≤ 34000*a.K*a.D^3 := by
  obtain ⟨l,r⟩ := size_mono a
  constructor
  · rw [geometryQubits,geometryScratch]
    linarith only [extra_bound a,Compact.bits_bound a,l,r,Nat.zero_le a.K]
  · apply (Program.oracle_gates_le _ _ _).trans
    change 30*(Ends.result a o).size + Compact.bits a ≤ _
    linarith only [Ends.result_bound a o,Compact.bits_bound a,l,r,Nat.zero_le a.K]

variable {R S : YoungDiagram} (c : Compatible R S) {a} (w : (window c).Placement a)
    {o : ℕ} {T : Table a} (offset : w.offset = (o:ℝ)) (fit : Fits R S a.d o)
    (h : Covers R S T) (v : Bool)

include offset fit h in
theorem geometry_clean (y : Bits (Compact.bits a)) :
    eval (geometryWord a o) (ket (layout (geometryScratch a) (profile a v T) y)) =
      ket (layout (geometryScratch a) (profile a v T) (fun i => y i ^^ Compact.signed c w i)) := by
  have e := Program.oracle_basis (geometryJob a o).program (Ends.result_bound a o)
    (geometryJob a o).output (profile a v T) y
  unfold Program.addAnswer at e
  rw [geometry_ready c w offset fit h v] at e
  exact e

include offset fit h in
theorem geometry_write :
    eval (geometryWord a o) (ket (layout (geometryScratch a) (profile a v T)
      (fun _ : Fin (Compact.bits a) => false))) =
      ket (layout (geometryScratch a) (profile a v T) (Compact.signed c w)) := by
  rw [geometry_clean c w offset fit h v]
  simp

include offset fit h in
theorem geometry_erase :
    eval (geometryWord a o) (ket (layout (geometryScratch a) (profile a v T)
      (Compact.signed c w))) =
      ket (layout (geometryScratch a) (profile a v T) (fun _ => false)) := by
  rw [geometry_clean c w offset fit h v]
  simp

end Cuts
end Fourier.Staircase.Cauchy
