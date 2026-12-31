import Fourier.StaircaseCauchyBands

/-!
# Both endpoint arrays enumerate the required addresses

Labels are ordered by decreasing row key. The translated coordinates
therefore increase strictly in the two independent label orders.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends
open Rows (Room)

def array {a : Plan} (R S : YoungDiagram) (T : Table a) (o : ℕ) (right : Bool)
    (i : Room a) :=
  Band.entry a.d (live R S T right i) (number S T o right i)

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan} {T : Table a}
    (w : (window c).Placement a) {o : ℕ} (offset : w.offset = (o:ℝ))
    (fit : Fits R S a.d o) (h : Covers R S T)

include offset fit in
theorem x_val (x : (window c).X) :
    w.x x = S.rowLen (key c x.val) + o - key c x.val := by
  have bound := (active_bound (key_active c x.val)).trans fit.1
  apply Nat.cast_injective (R := ℝ)
  rw [w.x_at,x_content,offset,Nat.cast_sub (by omega),Nat.cast_add]
  ring

include offset fit in
theorem y_val (y : (window c).Y) :
    w.y y = R.rowLen (ordinaryRow c y) + o - key c y.val := by
  have bound := (active_bound (key_active c y.val)).trans fit.1
  apply Nat.cast_injective (R := ℝ)
  rw [w.y_at,y_content,offset,Nat.cast_sub (by omega),Nat.cast_add]
  ring

include offset fit in
theorem x_inc : StrictMono w.x := by
  intro x z e
  change key c z.val < key c x.val at e
  have := S.rowLen_anti _ _ e.le
  have := (active_bound (key_active c x.val)).trans fit.1
  rw [x_val c w offset fit,x_val c w offset fit]
  omega

include offset fit in
theorem y_inc : StrictMono w.y := by
  intro y z e
  change key c z.val < key c y.val at e
  have lt : ordinaryRow c z < ordinaryRow c y := by rw [ordinary_index,ordinary_index c y] at e; omega
  have := R.rowLen_anti _ _ lt.le
  have := (active_bound (key_active c y.val)).trans fit.1
  rw [y_val c w offset fit,y_val c w offset fit]
  omega

include offset fit h in
theorem row_hits : Band.Hits w.x (array R S T o false) := by
  refine Band.build (live R S T false) (number S T o false)
    (fun x : (window c).X => key c x.val) (fun i => (tile T i).hi)
    w.x_fit (x_inc c w offset fit) (row_found c h w offset fit)
    (row_exists c h) (unique_slot h false) ?_
  intro x i e
  dsimp only at e
  rw [x_val c w offset fit,e]
  rfl

include offset fit h in
theorem col_hits : Band.Hits w.y (array R S T o true) := by
  refine Band.build (live R S T true) (number S T o true)
    (fun y : (window c).Y => key c y.val) (fun i => (tile T i).hi)
    w.y_fit (y_inc c w offset fit) (col_found c h)
    (col_exists c h) (unique_slot h true) ?_
  intro y i e
  dsimp only at e
  have eq := end_rows h (e.symm.trans (ordinary_index c y))
  rw [y_val c w offset fit,eq.1,e]
  rfl

end Ends
end Cuts
end Fourier.Staircase.Cauchy
