import Fourier.StaircasePortLists

/-!
# A public word from two column-height histograms

The two arrays need neither a common order nor precomputed cut points.
All temporary data are erased in the same approximation bound as the
basic exterior sector.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT Cauchy Cauchy.Cuts DiagramWindow Strip Exterior Exterior.Batch

variable {a : FiniteExterior.Plan} (o : ℕ) (hd : 0 < a.d) (K : Synthesis.Routine)
    {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)
    (A B : Runs.ListAt a)

def source (i : (window c).In h) :=
  label a o hd (Runs.input a (vertical s) (orient s R) (orient s S) A B) (Raw.left c le w i)

def target (i : (window c).Out h) :=
  label a o hd (Runs.input a (vertical s) (orient s R) (orient s S) A B) (Raw.right c le w i)

def start (x : Space ((window c).In h)) :=
  put a o hd (Runs.input a (vertical s) (orient s R) (orient s S) A B) (Raw.start c le w x)

def finish (x : Space ((window c).Out h)) :=
  put a o hd (Runs.input a (vertical s) (orient s R) (orient s S) A B) (Raw.finish c le w x)

theorem input (x : Space ((window c).In h)) :
    start o hd c le w A B x = ∑ i, x i • ket (source o hd c le w A B i) := by
  simp only [start,Raw.start,map_sum,map_smul,column,source]

theorem output (x : Space ((window c).Out h)) :
    finish o hd c le w A B x = ∑ i, x i • ket (target o hd c le w A B i) := by
  simp only [finish,Raw.finish,map_sum,map_smul,column,target]

include hk in
theorem norm (x : Space ((window c).In h)) :
    ‖start o hd c le w A B x‖ = ‖x‖ := by
  rw [start,LinearIsometry.norm_map,Raw.norm c le w hk]

include hk in
theorem action (offset : w.offset = (o:ℝ)) (fit : Fits (orient s R) (orient s S) a.d o)
    (ha : Runs.Describes a (orient s R) A) (hb : Runs.Describes a (orient s S) B)
    (x : Space ((window c).In h)) :
    dist (eval (word a o hd K) (start o hd c le w A B x))
      (finish o hd c le w A B ((Sweep.Marks.core c h (decoration c)).toEuclideanLin x)) ≤
        tol a.r * ‖x‖ := by
  obtain ⟨T,cov,read⟩ := Runs.ready ha hb fit (vertical s)
  rw [start,finish,distance a o hd K _ _ _ read]
  have e := Cross.action o hd K c le w T hk offset fit cov x
  unfold Cross.stateIn Cross.stateOut at e
  exact e

end Fourier.Staircase.Port.Lists
