import Fourier.StaircasePortPlateau
import Fourier.StaircaseCauchyGeometryJob

/-!
# A public crossing controlled only by interval data and the free mask

The coordinate and parity computations are fixed Boolean programs,
including for a coherent mixture of orientations and exterior degrees.
Their answers and all saved operations are internal to this circuit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Cross
open CliffordT DiagramWindow Exterior Exterior.Batch Cauchy Strip

variable (a : FiniteExterior.Plan) (o : ℕ) (hd : 0 < a.d) (K : Synthesis.Routine)

abbrev wires := Plateau.wires (Cuts.geometryJob a o) o hd

def word : Circuit (wires a o hd) :=
  Plateau.word (Cuts.geometryJob a o) o hd K

variable {a} {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)
    (T : Cuts.Table a)

def codeIn (i : (window c).In h) :=
  Plateau.label (Cuts.geometryJob a o) o hd (vertical s) T (Raw.left c le w i)
def codeOut (i : (window c).Out h) :=
  Plateau.label (Cuts.geometryJob a o) o hd (vertical s) T (Raw.right c le w i)

def stateIn (x : Space ((window c).In h)) :=
  Plateau.load (Cuts.geometryJob a o) o hd (vertical s) T (Raw.start c le w x)

def stateOut (x : Space ((window c).Out h)) :=
  Plateau.load (Cuts.geometryJob a o) o hd (vertical s) T (Raw.finish c le w x)

theorem input (x : Space ((window c).In h)) :
    stateIn o hd c le w T x = ∑ i, x i • ket (codeIn o hd c le w T i) := by
  rw [stateIn,Raw.start,map_sum]
  exact Finset.sum_congr rfl fun i _ =>
    (map_smul _ _ _).trans (congrArg (x i • ·)
      (Plateau.column (Cuts.geometryJob a o) o hd (vertical s) T (Raw.left c le w i)))

theorem output (x : Space ((window c).Out h)) :
    stateOut o hd c le w T x = ∑ i, x i • ket (codeOut o hd c le w T i) := by
  rw [stateOut,Raw.finish,map_sum]
  exact Finset.sum_congr rfl fun i _ =>
    (map_smul _ _ _).trans (congrArg (x i • ·)
      (Plateau.column (Cuts.geometryJob a o) o hd (vertical s) T (Raw.right c le w i)))

include hk in
theorem norm (x : Space ((window c).In h)) :
    ‖stateIn o hd c le w T x‖ = ‖x‖ := by
  rw [stateIn,LinearIsometry.norm_map,Raw.norm c le w hk]

theorem action (hk : residual c h ≤ a.K) (offset : w.offset = (o:ℝ))
    (fit : Cuts.Fits (orient s R) (orient s S) a.d o)
    (cov : Cuts.Covers (orient s R) (orient s S) T)
    (x : Space ((window c).In h)) :
    dist (eval (word a o hd K) (stateIn o hd c le w T x))
      (stateOut o hd c le w T ((Sweep.Marks.core c h (decoration c)).toEuclideanLin x)) ≤
        tol a.r * ‖x‖ := by
  unfold word stateIn stateOut wires
  exact Plateau.action (Cuts.geometryJob a o) o hd c le w hk offset fit cov
    (Cuts.geometry_ready c w offset fit cov (vertical s)) K x

end Fourier.Staircase.Port.Cross
