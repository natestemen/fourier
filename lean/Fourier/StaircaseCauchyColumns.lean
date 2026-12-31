import Fourier.StaircaseCauchyEngine

/-!
# Clean-column estimates for the raw Clifford+T references

Undoing the initial Hadamards on both sides lets inactive particles
pass through unchanged. This rotates the signal by the same unitary
on both sides, so the desired overlap is unchanged.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel isometry)
open Particle (product_iso inverse_iso)

theorem labels_mul {I J : Type} [Fintype J] {n : ℕ} [DecidableEq J]
    (f : J → Bits n) (u : I → J) : atLabel f * atLabel u = atLabel (f ∘ u) := by
  ext x i
  rw [Fmm.Square.Pulse.write]
  rfl

theorem fan_mul {I : Type} [Fintype I] [DecidableEq I] {a : Plan} {n : ℕ}
    (f : Bits n → Bits n) (u : Seeds a I n) :
    atLabel f * fan u = fan (f ∘ u) := by
  rw [fan,fan,← Matrix.mul_assoc,labels_mul]

namespace Wires
variable {a : Plan} {n h : ℕ} {I : Type} [Fintype I] [DecidableEq I]
    (w : Wires a n) (right : Bool) (R C : Dictionary (h+1) a.d)
    (src : I ↪ Bits (a.d+1)) (rank : I ↪ Bits n)
    (tag : ∀ i, rank i w.run = false)

def tagged (i : Fin a.J × I) :=
  fill w.desc (w.start right src i.2) (address a i.1)

theorem H_start :
    w.H * atLabel (w.start right src) = fan (w.tagged right src) := by
  ext y i
  have blank : ∀ j, w.start right src i (w.desc j) = false := fun j => w.rd_desc _ j
  rw [Fmm.Square.Pulse.write,H,Local.matrix,Matrix.of_apply,spread_basis a w.desc _ blank]
  have h := congrArg (fun x : State n => x y) (fan_basis (w.tagged right src) i)
  have e : (fan (w.tagged right src)).toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) y =
      fan (w.tagged right src) y i := by
    simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,EuclideanSpace.basisFun_apply]
  exact h.symm.trans e

theorem columns :
    w.launch right R C src rank tag * atLabel rank =
      w.Hᴴ * (w.processor right R C *
        fan (w.ready right src (choose right R C) (choose (!right) R C))) := by
  have eq : Exchange.swap (w.pair right src rank tag) ∘ rank = w.start right src :=
    funext fun i => Exchange.swap_at (w.pair right src rank tag) (.inl i)
  have e : w.clean right ∘ w.guard right R C ∘ w.tagged right src =
      w.ready right src (choose right R C) (choose (!right) R C) :=
    funext (w.prepared right src _ _)
  simp only [launch,drive,core,shift,Matrix.mul_assoc,labels_mul,eq,H_start,fan_mul,Function.comp_assoc,e]

variable {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (S : Strict a X Y)

def signalMap := w.Hᴴ * atLabel (w.out S)

theorem signal_iso : (w.signalMap S)ᴴ * w.signalMap S = 1 :=
  product_iso (inverse_iso w.H_iso) (isometry _ (w.out_inj S))

variable {m c k : ℕ} {S R C} (A : Layer m c k (h+1) a.d a.R (g a)) (tab : Loaded S R C)

include tab in
theorem right_error (side : A.side = true) (rank : Option Y ↪ Bits n)
    (tag : ∀ i, rank i w.run = false) (z : Exterior.Space (Option Y)) :
    dist ((w.launch true R C S.colLabel rank tag * atLabel rank).toEuclideanLin z)
      ((w.signalMap S * Fmm.uniform a S.geom.right).toEuclideanLin z) ≤
    ((a.d:ℝ)+2)*Fmm.Gate.allowance a*‖z‖ := by
  have e := right_launch A (fun _ : Unit => R) (fun _ => R) (fun _ => C) ()
    tab side rfl (w.origin _ _ _ _) (w.right_wires S) (w.right_output tab) z
  rw [w.processor_eq true R C A (fun _ : Unit => R) (fun _ => R) (fun _ => C) () side rfl rfl rfl] at e
  rw [columns,signalMap,Matrix.mul_assoc w.Hᴴ,apply_mul w.Hᴴ,apply_mul w.Hᴴ,dist_eq_norm_sub,
    ← map_sub,norm_of_columns (inverse_iso w.H_iso),← dist_eq_norm_sub]
  exact e

include tab in
theorem left_error (side : A.side = false) (rank : X ↪ Bits n)
    (tag : ∀ i, rank i w.run = false) (z : Exterior.Space X) :
    dist ((w.launch false R C S.rowLabel rank tag * atLabel rank).toEuclideanLin z)
      ((w.signalMap S * Fmm.uniform a S.geom.left).toEuclideanLin z) ≤
    ((a.d:ℝ)+2)*Fmm.Gate.allowance a*‖z‖ := by
  have e := left_launch A (fun _ : Unit => C) (fun _ => R) (fun _ => C) ()
    tab side rfl (w.origin _ _ _ _) (w.left_wires S) (w.left_output tab) z
  rw [w.processor_eq false R C A (fun _ : Unit => C) (fun _ => R) (fun _ => C) () side rfl rfl rfl] at e
  rw [columns,signalMap,Matrix.mul_assoc w.Hᴴ,apply_mul w.Hᴴ,apply_mul w.Hᴴ,dist_eq_norm_sub,
    ← map_sub,norm_of_columns (inverse_iso w.H_iso),← dist_eq_norm_sub]
  exact e

end Wires
end Fourier.Staircase.Cauchy
