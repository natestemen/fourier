import Fourier.StaircaseEndWalk
import Fourier.StaircaseEndBridge

/-!
# Erasing the smaller representation

Once the expanded code has been written, its entire query workspace
is free. A second Boolean computation may reuse these wires. Its size
is charged once and does not enter the per-coordinate cost.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open Sweep.Mobile.MeetingEdge CliffordT CliffordT.Boolean

variable {n m q k Q : ℕ} (F : Wire.Field n q)

def twin (m : ℕ) : Wire.Field (n+m) (q+m) where
  code x := Fin.append (F.code (x ∘ Fin.castAdd m)) (x ∘ Fin.natAdd n)
  loc := together F.loc (Function.Embedding.refl _)
  atLoc x i := by
    cases i using Fin.addCases with
    | left i =>
      simp [together,join,left,Cauchy.Control.front,F.atLoc]
    | right i =>
      simp [together,join,right]
  elsewhere x i miss := by
    cases i using Fin.addCases with
    | right i => exact (miss ⟨i.natAdd n,by simp [together,join,right]⟩).elim
    | left i =>
      rw [Fin.append_left,Fin.append_left]
      apply F.elsewhere
      rintro ⟨j,rfl⟩
      exact miss ⟨j.castAdd m,by simp [together,join,left,Cauchy.Control.front]⟩

theorem twin_code (x : Bits n) (y : Bits m) :
    (twin F m).code (Fin.append x y) = Fin.append (F.code x) y := by
  have l : Fin.append x y ∘ Fin.castAdd m = x := funext fun _ => Fin.append_left _ _ _
  have r : Fin.append x y ∘ Fin.natAdd n = y := funext fun _ => Fin.append_right _ _ _
  simp only [twin,l,r]

@[simp] theorem twin_cost (m : ℕ) : (twin F m).cost = F.cost := by
  change Wire.ones (Fin.append (F.code (blank _)) (blank m)) = _
  rw [Wire.ones_append,Wire.ones_blank,Nat.add_zero]
  rfl

def inject (k m : ℕ) :=
  (twin ((Wire.Field.identity n).post (blank k)) m)

def insert (n m k : ℕ) := ((Wire.Field.identity m).pre (blank (n+k)))

def erase (A : Job m n) : Circuit (n+A.size+m) :=
  reverse (place (Port.Convert.turn m n A.size) (Port.Convert.oracle A le_rfl))

theorem erase_cost (A : Job m n) : (erase A).length ≤ 30*A.size+n := by
  rw [erase,reverse_length,place_length]
  exact Program.oracle_gates_le _ _ _

theorem erase_at (A : Job m n) (x : Bits n) (y : Bits m)
    (correct : A.program.answer A.output y = x) :
    eval (erase A) (ket ((inject (n := n) A.size m).code (Fin.append x y))) =
      ket ((insert n m A.size).code y) := by
  rw [inject,twin_code]
  apply undo
  apply place_basis
  · intro j miss
    exact (miss ⟨Port.Convert.exchange n m A.size j,Port.Convert.left n m A.size j⟩).elim
  have e : blank (n+A.size) = Fin.append (blank n) (blank A.size) := by
    funext i
    cases i using Fin.addCases <;> simp only [Fin.append_left,Fin.append_right] <;> rfl
  change eval _ (ket (Fin.append (blank (n+A.size)) y ∘ Port.Convert.turn _ _ _)) =
      ket (Fin.append (Fin.append x (blank A.size)) y ∘ Port.Convert.turn _ _ _)
  rw [e,layout,layout,Port.Convert.rearrange,Port.Convert.rearrange]
  exact Port.Convert.action _ _ _ _ correct

def lift (fit : n ≤ Q) (C : Circuit n) := ((Pulse.literal C).room fit).gates

theorem lift_length (fit : n ≤ Q) (C : Circuit n) : (lift fit C).length = C.length := by
  rw [lift,Pulse.length_room,Pulse.gates_literal]

theorem lift_at (fit : q ≤ Q) (C : Circuit q) (G : Wire.Field m q) (x : Bits n) (y : Bits m)
    (act : eval C (ket (F.code x)) = ket (G.code y)) :
    eval (lift fit C) (ket ((F.expand fit).code x)) = ket ((G.expand fit).code y) := by
  rw [lift,Wire.Field.expand_ket,Pulse.room_eval,act,Wire.Field.expand_ket]

end Fourier.Staircase.Profile.EdgeScan.Stream
