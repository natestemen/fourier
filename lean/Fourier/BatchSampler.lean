import Fourier.BatchSequence
import Fourier.FmmLaunchRates

/-!
# Physical simultaneous traversal of every prefix level

The gate list is a function of the public wiring alone. In the ideal
lane matrix, the sampler requests both rounded masses from the
dictionary retained on the data code. The most significant digit
acts first. Each stage reuses the same work qubits.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Fmm.Rect.Layer
open CliffordT CliffordT.Synthesis FiniteExterior Exterior Exterior.Batch
variable {n m c k h g : ℕ} {T : Type} [Fintype T] (a : Plan) (K : Routine)
    (A : Layer m c k h a.d a.R g)
    (E : LaneMap T n m k) (r : Route n a.d g) (D : T → Dictionary h a.d)

def room (a : Plan) (g h c : ℕ) := Bank.twoCash g h a.d a.R c
def bits (a : Plan) := a.R+a.R+1
def wires (a : Plan) (m c k h g : ℕ) :=
  m + room a g h c + k*bits a + Ratio.work a a.R + 1

def turn (j : Fin (a.d+1)) : Circuit (wires a m c k h g) :=
  Ratio.layer a K (A.loader j) (Function.Embedding.refl _)
    (show a.R ≤ 2*a.R by omega) (E.wire (r.partner j))

def sampler := Digit.flatten (turn a K A E r) (List.finRange (a.d+1))

def code (c h g : ℕ) := Ratio.blank a E (room a g h c) (bits a) a.R

def angle (j : Fin (a.d+1)) (t : T) (x : Bits n) := Ratio.angle (A.answer r D j t x)

def kernel (j : Fin (a.d+1)) (t : T) := coin (r.partner j) (angle a A r D j t)

def walk := chain (kernel a A r D) (List.finRange (a.d+1))

omit [Fintype T] in
theorem stable (j : Fin (a.d+1)) (t : T) (x : Bits n) :
    A.answer r D j t (CliffordT.flip (r.partner j) x) = A.answer r D j t x :=
  r.stable _ _ _ _ _

omit [Fintype T] in
theorem columns (j : Fin (a.d+1)) (t : T) :
    (kernel a A r D j t)ᴴ * kernel a A r D j t = 1 :=
  coin_columns _ _ (fun x => congrArg Ratio.angle (stable a A r D j t x))

omit [Fintype T] in
theorem sampler_columns (t : T) : (walk a A r D t)ᴴ * walk a A r D t = 1 :=
  chain_columns (kernel a A r D) (columns a A r D) (List.finRange (a.d+1)) t

set_option maxHeartbeats 600000 in
theorem sampler_error (V : A.Represents E r D)
    (z : Block T k (Bits n)) :
    dist (eval (sampler a K A E r) (code a E c h g z))
      (code a E c h g (mix (walk a A r D) z)) ≤
        ((a.d:ℝ)+1)*(k*Fmm.Gate.allowance a)*‖z‖ := by
  have e := rollout (kernel a A r D) (code a E c h g) (turn a K A E r) (columns a A r D)
    (fun j => Ratio.layer_error a K (A.loader j) E (r.partner j) (Function.Embedding.refl _)
      (show a.R ≤ 2*a.R by omega) _ (V.locality j) (stable a A r D j))
    (List.finRange (a.d+1)) z
  simpa only [List.length_finRange,Nat.cast_add,Nat.cast_one] using e

end Fourier.Fmm.Rect.Layer
