import Fourier.StaircaseProfileSplice

/-!
# Routing and cleaning the two families of permutations

Only three exact basis actions are needed. The central one relabels
factoradic strings by the two-axis permutation algorithm. The second
use of the bank is the adjoint of the same synthesized gate word.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Synthesis Sweep Peel Strip

private theorem regroup {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ]
    {q : ℕ} (P : Pulse q) (R : Circuit q) (e : α ≃ β × γ)
    (u : α → ℂ) (v : β → ℂ) (w : γ → ℂ)
    (X : State q) (Y : β → State q) (f : α → State q) (g : β → γ → State q)
    (start : P.exactOp X = ∑ z, u z • f z)
    (stop : ∀ a, P.exactOp (Y a) = ∑ z, w z • g a z)
    (route : ∀ a z, eval R (f (e.symm (a,z))) = g a z)
    (factor : ∀ a z, u (e.symm (a,z)) = v a * w z) :
    P.undo.exactOp (eval R (P.exactOp X)) = ∑ a, v a • Y a := by
  rw [start,← Equiv.sum_comp e.symm (fun z => u z • f z),Fintype.sum_prod_type,map_sum,map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  conv_rhs =>
    rw [← P.cancel (Y a),stop,← map_smul,Finset.smul_sum]
  congr 1
  rw [map_sum]
  exact Finset.sum_congr rfl fun z _ => by rw [map_smul,route,factor,smul_smul]

variable {N p t b m n : ℕ} {s : Orientation}
    (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes)
    (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (space : Fits N p t b (tagWidth b) m)

structure Route (space : Fits N p t b (tagWidth b) m) where
  enough : radixWidth N p t b ≤ Site.fullSize b m
  enter : Circuit (Site.fullSize b m)
  relabel : Circuit (Site.fullSize b m)
  leave : Circuit (Site.fullSize b m)
  first : ∀ x, eval enter (supplied b m x) = freshFull W Y A d fit large x enough
  act : ∀ x a z, eval relabel (packedFull W Y A d fit large x enough
    ((splice W Y A d x).run.symm (a,z))) = packedShort W Y A d fit large x enough a z
  last : ∀ x a, eval leave (freshShort W Y A d fit large x enough a) =
    stage space (marked W Y A d x b a) (empty N p t b)

namespace Route
variable {W Y A d fit large space} (R : Route W Y A d fit large space) (K : Routine)

def pulse :=
  let P := pairWord W A d fit large R.enough K
  ((((Pulse.literal R.enter).thenDo P).thenDo
    (Pulse.literal R.relabel)).thenDo P.undo).thenDo (Pulse.literal R.leave)

theorem actAt (x : W.Packed Y A d) :
    (R.pulse K).exactOp (supplied b m x) =
      ∑ a, mass W Y A d x a • stage space (marked W Y A d x b a) (empty N p t b) := by
  rw [pulse]
  simp only [Pulse.step,Pulse.literal_at,R.first]
  rw [regroup _ _ (splice W Y A d x).run _ _ _ _ _ _ _ (drawFull W Y A d fit large x R.enough K)
    (drawShort W Y A d fit large x R.enough K) (R.act x) (splice W Y A d x).weight, map_sum]
  exact Finset.sum_congr rfl fun a _ => by rw [map_smul,R.last]

def overhead := R.enter.length + R.relabel.length + R.leave.length

theorem cost :
    (R.pulse K).gates.length ≤ R.overhead +
      2*(W.meeting A d).letters * unitCost K (sizeBits N) (allocation N p t b).r := by
  simp only [pulse,overhead,Pulse.length_then,Pulse.length_undo,Pulse.gates_literal,pairWord,
    Pulse.length_room,Nat.mul_assoc]
  have := Factor.cost W A d fit large K (tagWidth b) (allocation N p t b).r
  let g := (prepare W A d fit large K (tagWidth b) (allocation N p t b).r).gates.length
  change R.enter.length + g + R.relabel.length + g + R.leave.length ≤ _
  change g ≤ _ at this
  omega

theorem err : (R.pulse K).err =
    2*((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  simp only [pulse,Pulse.err_then,Pulse.err_literal,Pulse.err_undo,pairWord,Pulse.err_room,
    error,zero_add,add_zero]
  ring

end Route
end Fourier.Staircase.Profile.Factor
