import Fourier.SingletonCarrier

/-!
# The transported row carrier is implemented by the local skew kernel
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slots
open Geometry Contents Young Strip Carrier.Circuit

variable {n j k i : ℕ} {a : Frontier} {cs : List RectangleSchedule.Cell}
    (A : Slots n k) (axis : Axis) (s : Orientation)

private theorem supported_cast {m : ℕ} {p : GroupN n} {a b : ℕ}
    (e : m = n) (hp : Supported p a b) :
    Supported ((Equiv.cast (congrArg GroupN e)).symm p) a b := by
  subst m
  exact hp

def rowBand (hj : j ≤ n) (g : GroupN k) : RowBand s n j where
  a := A.offset
  b := A.offset+k
  valid := Nat.le_add_right _ _
  fit := A.fit
  reach := hj
  p := (retype s hj).symm (A.perm g)
  support := supported_cast (total_rank s hj) (A.supported g)

private theorem translate_cast {m : ℕ} (e : m = n) (axis : Axis)
    (p : GroupN n) (x : GroupN n → ℂ) :
    axis.translate p x ∘ Equiv.cast (congrArg GroupN e) =
      axis.translate ((Equiv.cast (congrArg GroupN e)).symm p)
        (x ∘ Equiv.cast (congrArg GroupN e)) := by
  subst m
  rfl

theorem carrier_via (av : Ready n n a cs) (hj : j ≤ n) (g : GroupN k)
    (x : GroupN (Total s n j) → ℂ) :
    A.carrier axis s av g (atCut s hj av x) =
      atCut s hj av (axis.translate ((retype s hj).symm (A.perm g)) x) := by
  let y := x ∘ (retype s hj).symm
  have hy : y ∘ retype s hj = x := funext fun i => congrArg x ((retype s hj).symm_apply_apply i)
  have h := A.carrier_at axis s av g y
  rw [cutMap_eq s hj,cutMap_eq s hj,hy] at h
  have e : axis.translate (A.perm g) y ∘ retype s hj =
      axis.translate ((retype s hj).symm (A.perm g)) (y ∘ retype s hj) :=
    translate_cast (total_rank s hj) axis _ _
  rw [e,hy] at h
  exact h

theorem local_row (av : Ready n n a cs) (hj : j ≤ n) (g : GroupN k)
    (h : (A.rowBand s hj g).Correct a cs) (v : (grid s).Cut a cs → ℂ) :
    A.carrier .rows s av g v = (A.rowBand s hj g).kernel.act v := by
  obtain ⟨x,rfl⟩ := (atCutEquiv s hj av).surjective v
  rw [atCutEquiv_apply,carrier_via,Axis.translate_row]
  exact (h av x).symm

theorem row_straight (hj : j ≤ n) (g : GroupN k) (v : State s n j → ℂ) :
    A.carrier .rows s (seam_ready n hj) g v = (A.rowBand s hj g).kernel.act v :=
  A.local_row s _ hj g (A.rowBand s hj g).straight v

theorem row_lower (hj : j < n) (hi : i ≤ n) (h : i ≤ A.offset)
    (g : GroupN k) (v : (grid s).Cut (frontier n n i j) (unspent n i j) → ℂ) :
    A.carrier .rows s (frontier_ready hj hi) g v =
      (A.rowBand s hj.le g).kernel.act v :=
  A.local_row s _ hj.le g ((A.rowBand s hj.le g).lower hj h) v

theorem row_upper (hj : j < n) (hi : i ≤ n) (h : A.offset+k ≤ i)
    (g : GroupN k) (v : (grid s).Cut (frontier n n i j) (unspent n i j) → ℂ) :
    A.carrier .rows s (frontier_ready hj hi) g v =
      (A.rowBand s hj g).kernel.act v :=
  A.local_row s _ hj g ((A.rowBand s hj g).upper hi h) v

end Fourier.RectangleSchedule.UnitGrid.Slots
