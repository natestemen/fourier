import Fourier.StaircaseCauchyWord

/-!
# Reusing the antisymmetric transfer bank and its two sign tests

The setup circuit has a computational-basis specification. It places
the retained tables alongside the existing particle words. We undo
it on the whole logical bank after the launch, charging both lists.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
namespace Star

abbrev MachineAt (a : Plan) (m : ℕ) :=
  Machine (guarded a) (Particle.Seeds a) (Antisym.bits a) m (2^a.height)
abbrev TableAt (a : Plan) (m : ℕ) := Table (guarded a) (Antisym.bits a) m

variable {a : Plan} {m q t : ℕ} (M : MachineAt a m) (K : Routine)
    (enough : m + scratch (guarded a) ≤ q)
    (fit : data a ≤ q) (cap : t ≤ a.K)
    (prep : Circuit q) (B : TableAt a m)

def setup : Prop :=
  ∀ u x, eval prep (ket (Source.pad fit (bank a cap (u,x)))) =
    ket (Source.pad (Machine.room enough) (M.E.encode (u,Address.raw a cap ∘ x)))

theorem enter (boot : setup M enough fit cap prep) :
    Runs (view fit cap) (Particle.common M.E (Machine.room enough)) prep
      (atLabel (Address.raw a cap)) 0 := by
  intro z
  rw [zero_mul,dist_le_zero]
  apply from_columns
  intro u x
  simp only [Particle.tensor_at,ite_smul,zero_smul,one_smul,Finset.sum_ite_eq',
    Finset.mem_univ,if_true]
  exact boot u x

def launch (right : Bool) := prep ++ M.word (Address.wires a) right K enough B ++ reverse prep

theorem price (right : Bool) :
    (launch M K enough prep B right).length ≤
      2*prep.length + (8*10^11*16^6)*(K.factor+1)*a.K*a.D^6 := by
  rw [launch,List.length_append,List.length_append,reverse_length]
  have p := M.price (Address.wires a) right K enough B
  have t := Nat.mul_le_mul_left (4*10^11*(K.factor+1)) (Particle.Tagged.guarded_cost a 6)
  linarith only [p,t]

variable {I : Type} [Fintype I] [LinearOrder I]
    (same : Fintype.card I = t) (right : Bool) (src : I ↪ Bits ((guarded a).d+1))
    (R C : Dictionary (h (guarded a)) (guarded a).d)

def pair := (Address.wires a).pair right src (Address.rank a cap same) (Address.rank_tag a cap same)

set_option maxHeartbeats 800000 in
theorem runs (res : Resident M.C M.E R C)
    (mount : M.Mounted B (pair cap same right src)) (boot : setup M enough fit cap prep) :
    Runs (view fit cap) (view fit cap) (launch M K enough prep B right)
      (Padding.extend (2^a.height) (Address.restrict a cap right R C same src))
      (Particle.Tagged.synthesis a) := by
  have e := M.runs (Address.wires a) right K enough B R C src
    (Address.rank a cap same) (Address.rank_tag a cap same) res mount
  have h := enter M enough fit cap prep boot
  have r := Particle.join_runs (V := fun _ => Address.rawLaunch a cap right R C same src)
    (Padding.columns _ (Address.unitary a cap right R C same src))
    (isometry _ (Address.raw a cap).injective) h h e
    (fun _ => Address.padded cap same right R C src)
  apply r.weaken
  change 0 + ((a.d:ℝ)+2)*(a.round.K * Fmm.Gate.allowance (guarded a)) + 0 ≤ _
  unfold Particle.Tagged.synthesis Particle.Tagged.arithmetic
  linarith only

end Star
end Fourier.Staircase.Cauchy
