import Fourier.StaircaseCauchyCost

/-!
# Geometry-controlled signed window

All records use the same tape, gate list and precision schedule.
The input and output ports include the signed forced-mode shuffles
from the window decomposition. The record itself is preserved.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck
open DiagramWindow
variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) (K : Routine) {d : ℕ}
    (le : Fintype.card (window c).Forced ≤ d) (hk : residual c d ≤ a.K)

abbrev geometry := w.strict (windowNodes c) (windowWeights c)
def record : Bits (size a) :=
  letI : LinearOrder (Option (window c).Y) := (inferInstance : LinearOrder (WithTop (window c).Y))
  initial (geometry c w)

def capacity (a : Plan) : data a ≤ working a := fit (a := a) (q := working a) le_rfl

def input (x : Exterior.Space ((window c).In d)) : State (qubits a) :=
  Control.embed (record c w) (working a) (entry c le w (capacity a) hk x)
def output (y : Exterior.Space ((window c).Out d)) : State (qubits a) :=
  Control.embed (record c w) (working a) (DiagramWindow.exit c le w (capacity a) hk y)

private theorem carry {q r : ℕ} {G : Circuit (q+r)} {U : Circuit q} {v : Bits r}
    (run : Control.Runs v G U) (x y : State q) {δ : ℝ}
    (h : dist (eval U x) y ≤ δ) :
    dist (eval G (Control.embed v q x)) (Control.embed v q y) ≤ δ := by
  rw [run,(Control.embed _ _).isometry.dist_eq]
  exact h

local instance topOrder {α : Type} [LinearOrder α] : LinearOrder (Option α) :=
  (inferInstance : LinearOrder (WithTop α))

variable {q : ℕ} (enough : width a + scratch (guarded a) ≤ q)

set_option maxHeartbeats 600000 in
theorem placed_static (x : Exterior.Space ((window c).In d)) :
    dist (eval (circuit (geometry c w) enough K) (entry c le w (fit enough) hk x))
      (DiagramWindow.exit c le w (fit enough) hk (((window c).block d).toEuclideanLin x)) ≤
      tol a.r * ‖x‖ :=
  placed_error c le w (fit enough) (acts (geometry c w) enough K) hk x

set_option maxHeartbeats 600000 in
theorem placed (x : Exterior.Space ((window c).In d)) :
    dist (eval (physical K enough) (Control.embed (initial (geometry c w)) q
        (entry c le w (fit enough) hk x)))
      (Control.embed (initial (geometry c w)) q
        (DiagramWindow.exit c le w (fit enough) hk (((window c).block d).toEuclideanLin x))) ≤
      tol a.r * ‖x‖ :=
  carry (physical_run K enough (geometry c w)) _ _ (placed_static c w K le hk enough x)

end Deck
end Fourier.Staircase.Cauchy
