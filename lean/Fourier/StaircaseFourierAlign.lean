import Fourier.StaircaseFourierScanFiles

/-!
# Matching public processor instructions to a local file

An instruction may implement one gate by a controlled word and can
be surrounded by idle slots. Only its action on encoded basis states
is checked. Padding need not be the identity on dirty scratch. The
relation splits at arbitrary positions of the local list.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform.Timed.Factory
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {m n b p k q r base per : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)} {F : Factory m p b k}
  {space : (W.meeting A d).cells ≤ bitReserve b}

variable {i : ℕ} {plug : Bits k ↪ Bits q} {xs ys : Circuit k} {gs hs : Circuit q}

def Implements (plug : Bits k ↪ Bits q) (xs : Circuit k) (gs : Circuit q) :=
  ∀ x : Bits k, eval gs (Routing.ket (plug x)) = Code.encode plug (eval xs (Routing.ket x))

theorem Implements.on_state (h : Implements plug xs gs) (v : State k) :
    eval gs (Code.encode plug v) = Code.encode plug (eval xs v) := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr v]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Code.basis]
  exact congrArg (_ • ·) (h x)

theorem Implements.append (h : Implements plug xs gs) (j : Implements plug ys hs) :
    Implements plug (xs++ys) (gs++hs) := by
  intro x
  rw [eval_append,h x,j.on_state,eval_append]

theorem Pins.maps (p : Pins k q plug) (xs : Circuit k) :
    Implements plug xs (place p.select xs) := by
  intro x
  have h := Routing.Resident.commute p.read p.same (Function.Embedding.refl _) xs (Routing.ket x)
  rw [place_self,Routing.ket,Code.basis] at h
  exact h

inductive Align (plug : Bits k ↪ Bits q) : Circuit k → Circuit q → Prop where
  | done {gs : Circuit q} (endcap : Implements plug [] gs) : Align plug [] gs
  | step {g : Gate k} {xs : Circuit k} {gs hs : Circuit q}
      (one : Implements plug [g] gs) (rest : Align plug xs hs) :
      Align plug (g::xs) (gs++hs)

namespace Align

theorem empty : Implements plug [] [] := by
  intro x
  change Routing.ket (plug x) = Code.encode plug (Routing.ket x)
  rw [Routing.ket,Routing.ket,Code.basis]

theorem copy (p : Pins k q plug) (xs : Circuit k) : Align plug xs (place p.select xs) := by
  induction xs with
  | nil => exact .done empty
  | cons g gs ih => exact .step (p.maps [g]) ih

theorem implements (h : Align plug xs gs) : Implements plug xs gs := by
  induction h with
  | done h => exact h
  | step h _ ih => exact h.append ih

theorem split (h : Align plug (xs++ys) gs) :
    ∃ U V, gs = U ++ V ∧ Implements plug xs U ∧ Align plug ys V := by
  induction xs generalizing gs with
  | nil => exact ⟨[],gs,rfl,empty,h⟩
  | cons g ts ih =>
    cases h with
    | @step _ _ us vs first more =>
      obtain ⟨a,b,rfl,x,y⟩ := ih more
      exact ⟨us++a,b,(List.append_assoc ..).symm,first.append x,y⟩

theorem suffix (h : Align plug xs gs) (idle : Implements plug [] hs) :
    Align plug xs (gs++hs) := by
  induction h with
  | done eq => exact .done (eq.append idle)
  | step first _ ih =>
    rw [List.append_assoc]
    exact .step first ih

end Align

theorem encode_refl (x : State k) : Code.encode (Function.Embedding.refl _) x = x := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
  simp only [map_sum,map_smul,Code.basis]
  rfl

end Fourier.Staircase.Transform.Timed.Factory
