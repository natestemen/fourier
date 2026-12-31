import Fourier.StaircaseSweepBandFourier
import Fourier.GridHilbert

/-!
# The squared masses of the saved Fourier files sum to one

A file contains two arrays of shape and tableau indices. Its branch
can have any norm, including zero. The calculation is for a pair of
arbitrary inputs, and allows a different orientation for every band.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

variable {n b : ℕ}

theorem input_ip (a c : GroupN n) (v w : GroupN n → ℂ) :
    ip (Cut.input a c v) (Cut.input a c w) = ip v w :=
  Equiv.sum_comp (route a c).symm (fun x => conj (v x) * w x)

theorem output_ip (a c : GroupN n) (v w : Label n → ℂ) :
    ip (Cut.output a c v) (Cut.output a c w) = ip v w := by
  obtain ⟨v,rfl⟩ := (fourier n).surjective v
  obtain ⟨w,rfl⟩ := (fourier n).surjective w
  rw [Cut.output_at,Cut.output_at]
  exact (parseval _ _).trans ((input_ip _ _ _ _).trans (parseval v w).symm)

theorem incoming_ip (j : Key b) : UnitaryAction (incoming n b j) :=
  fun _ v w => input_ip _ _ v w

private theorem restore_ip {I X : Type} [Fintype I] [Fintype X] {k : I → ℕ}
    [Fintype (Bank.MemoryFile k)] {D : Bank.Family k X}
    (ok : ∀ i, Law (D i)) (unit : ∀ i, UnitaryAction (D i))
    (b : ℕ) (d : Bands.Bank.Directions I) (js : List I)
    (v w : Bank.MemoryFile k → X → ℂ) :
    pairIP (Bands.Bank.restoreAll b D d js v) (Bands.Bank.restoreAll b D d js w) = pairIP v w := by
  induction js generalizing v w with
  | nil => rfl
  | cons j js ih =>
    rw [Bands.Bank.restoreAll,Bands.Bank.restoreAll,ih]
    let e := Equiv.piSplitAt j (fun i => Memory (k i))
    unfold pairIP
    rw [← Equiv.sum_comp e.symm,← Equiv.sum_comp e.symm (fun m => ip (v m) (w m)),
      Fintype.sum_prod_type_right,Fintype.sum_prod_type_right]
    refine Finset.sum_congr rfl fun r _ => ?_
    let m := e.symm (none,r)
    have upd (a : Memory (k j)) : e.symm (a,r) = Function.update m j a := by
      apply e.injective
      rw [Equiv.apply_symm_apply]
      apply Prod.ext
      · exact (Function.update_self j a m).symm
      · funext i
        change r i = Function.update m j a i.val
        rw [Function.update_of_ne i.property]
        exact (congrFun (congrArg Prod.snd (e.apply_symm_apply (none,r))) i).symm
    simp only [upd,Function.update_self]
    simp only [Function.update_idem]
    exact shift_ip (ok j) (unit j) (Carrier.save (Bands.seeds b (d j)))
      (fun a => v (Function.update m j a)) (fun a => w (Function.update m j a))

theorem prefix_ip (d : Bands.Bank.Directions (Key b)) (js : List (Key b)) (nd : js.Nodup)
    (v w : GroupN n → ℂ) :
    pairIP (Bands.Bank.saveAll (b/M) (incoming n b) d js v)
      (Bands.Bank.saveAll (b/M) (incoming n b) d js w) = ip v w := by
  let save := Bands.Bank.saveAll (b/M) (incoming n b) d js
  have undo (x : GroupN n → ℂ) :
      Bands.Bank.restoreAll (b/M) (incoming n b) d js (save x) = put (Bank.blank _) x :=
    Bands.Bank.direct_clear d (D := incoming n b) (F := incoming n b)
      (H := LinearMap.id) (b/M) law (fun _ _ _ => rfl) _ nd x
  apply (restore_ip law incoming_ip (b/M) d js (save v) (save w)).symm.trans
  rw [undo,undo,put_ip]

theorem file_ip (d : Bands.Bank.Directions (Key b)) (v w : GroupN n → ℂ) :
    (∑ f : File n b, ip (loaded d f v) (loaded d f w)) = ip v w :=
  prefix_ip d _ (once b) v w

theorem left_ip (s : Orientation) (f : File n b) (v w : GroupN n → ℂ) :
    ip ((branch f).left s v) ((branch f).left s w) = ip v w :=
  (anyCut_unitary s (branch f).reached _ _).trans (input_ip _ _ _ _)

end Fourier.Staircase.Transform
