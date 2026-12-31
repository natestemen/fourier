import Fourier.StaircaseCauchyPhysical

/-!
# One-lane matrix of the physical launch

The gate list reads two dictionaries on the shared tape. The induced
matrix depends only on their contents. We can therefore use a single
matrix on all spectator sectors of that tape.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel isometry)
open Particle (product_iso inverse_iso)

def choose {α : Type} (side : Bool) (r c : α) := if side then r else c

namespace Wires
variable {a : Plan} {n h : ℕ} (w : Wires a n) (right : Bool)
    (R C : Dictionary (h+1) a.d)

def H := Local.matrix (Hadamard.spread w.desc)
def guard := Arm.arm (a := a) (w.route right) w.run (choose right R C) (choose (!right) R C) right
def pulse : Circuit n := if right then [] else [.cx w.enable w.marker (w.distinct (by decide))]

theorem pulse_matrix : Local.matrix (w.pulse right) = atLabel (w.clean right) := by
  ext y x
  cases right
  · have inv := controlledFlip_inv (show w.enable ≠ w.marker from w.distinct (by decide))
    have e : controlledFlip w.enable w.marker y = x ↔ y = controlledFlip w.enable w.marker x :=
      ⟨fun h => by rw [← h,inv],fun h => by rw [h,inv]⟩
    simp [pulse,clean,Local.matrix,atLabel,eval_cons,CliffordT.Gate.cx_apply,ket,
      EuclideanSpace.basisFun_apply,PiLp.single_apply,e]
  · simp [pulse,clean,Local.matrix,atLabel,ket,EuclideanSpace.basisFun_apply,PiLp.single_apply]

def digit (j : Fin (a.d+1)) (_ : Unit) :=
  coin ((w.route right).partner j) (Lane.angle a (w.route right) (choose right R C) right j)

def processor := rounded (w.selection right) R C *
  chain (w.digit right R C) (List.finRange (a.d+1)) ()

set_option maxHeartbeats 800000 in
theorem processor_eq {m c k : ℕ} {T : Type} (A : Layer m c k (h+1) a.d a.R (g a))
    (D U V : T → Dictionary (h+1) a.d) (t : T)
    (s : A.side = right) (d : D t = choose right R C) (r : U t = R) (v : V t = C) :
    Particle.passMatrix a A (w.route right) D (w.selection right) U V t =
      w.processor right R C := by
  rw [Particle.passMatrix,processor]
  refine congrArg₂ (fun X Y : Particle.Op (Bits n) => X*Y) ?_ ?_
  · subst R C; rfl
  · unfold Layer.walk
    generalize List.finRange (a.d+1) = l
    induction l with
    | nil => rfl
    | cons j l ih =>
      rw [chain,chain,ih]
      have e : A.kernel a (w.route right) D j t = w.digit right R C j () := by
        apply congrArg (coin ((w.route right).partner j))
        funext x
        simp only [Layer.angle,Layer.answer,d,s,Lane.angle]
      rw [e]

theorem H_iso : w.Hᴴ * w.H = 1 := Local.matrix_iso _

theorem guard_iso : (atLabel (w.guard right R C))ᴴ * atLabel (w.guard right R C) = 1 :=
  mutate_iso _ _ (Arm.stable _ _ _ _ right (w.free right))

theorem clean_iso : (atLabel (w.clean right))ᴴ * atLabel (w.clean right) = 1 :=
  by rw [← pulse_matrix]; exact Local.matrix_iso _

theorem processor_iso :
    (w.processor right R C)ᴴ * w.processor right R C = 1 := by
  apply product_iso (rounded_iso _ _ _)
  apply chain_columns
  intro i t
  exact coin_columns _ _ (fun x => congrArg Ratio.angle
    ((w.route right).stable (choose right R C) a.R right i x))

def core := w.processor right R C * (atLabel (w.clean right) * atLabel (w.guard right R C))
def drive := w.Hᴴ * (w.core right R C * w.H)

theorem drive_iso : (w.drive right R C)ᴴ * w.drive right R C = 1 :=
  product_iso (inverse_iso w.H_iso) (product_iso (product_iso (w.processor_iso right R C)
    (product_iso (w.clean_iso right) (w.guard_iso right R C))) w.H_iso)

variable {I : Type} (src : I ↪ Bits (a.d+1)) (rank : I ↪ Bits n)
    (tag : ∀ i, rank i w.run = false)

def shift := atLabel (Exchange.swap (w.pair right src rank tag))

def launch := w.drive right R C * w.shift right src rank tag

theorem launch_iso :
    (w.launch right R C src rank tag)ᴴ * w.launch right R C src rank tag = 1 :=
  product_iso (w.drive_iso right R C) (Exchange.swap_iso _)

end Wires
end Fourier.Staircase.Cauchy
