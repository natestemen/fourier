import Fourier.StaircasePortTransfer

/-!
# The unsigned mask basis of an entire cell

These are the two classical labels that the remaining frontier
relabelings must write. Both gauge factors, including the degree
dependence, are implemented inside the public processor.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT DiagramWindow Exterior Exterior.Batch Cauchy Strip

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ} {a : FiniteExterior.Plan}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

def codeIn (i : (window c).In h) : Bits (wires a) :=
  Source.pad (fit a) (surfaceIn c (vertical s) w (Tail.inSet c le i))

def stateIn (x : Space ((window c).In h)) :=
  ∑ i, x i • ket (codeIn c le w i)

theorem prepare_in (i : (window c).In h) :
    eval (transfer a false) (ket (codeIn c le w i)) =
      gauge c (vertical s) (residual c h) • Sweep.Marks.phaseIn c (decoration c) le i •
        keep a (pair c (vertical s) a) (ket (Compact.bitsIn c le w hk i)) := by
  rw [transfer,eval_append,codeIn,pulse_at,input_sign,map_smul,mul_smul]
  unfold surfaceIn flat Compact.bitsIn
  rw [unsigned (input_cap c w) hk (Tail.inSet c le i) (Compact.signed c w) (pair c (vertical s) a)]
  rfl

theorem transition_in (x : Space ((window c).In h)) :
    eval (transfer a false) (stateIn c le w x) =
      gauge c (vertical s) (residual c h) • keep a (pair c (vertical s) a)
        (Compact.physicalIn c (decoration c) le w hk x) := by
  rw [stateIn,map_sum,Compact.expand_in,map_sum,Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,prepare_in c le w hk,map_smul,map_smul,smul_comm]

def codeOut (i : (window c).Out h) : Bits (wires a) :=
  Source.pad (fit a) (surfaceOut c (vertical s) w (Tail.outSet c le i))

def stateOut (x : Space ((window c).Out h)) :=
  ∑ i, x i • ket (codeOut c le w i)

theorem prepare_out (i : (window c).Out h) :
    eval (transfer a true) (ket (codeOut c le w i)) =
      gauge c (vertical s) (residual c h) • Sweep.Marks.phaseOut c (decoration c) le i •
        keep a (pair c (vertical s) a) (ket (Compact.bitsOut c le w hk i)) := by
  rw [transfer,eval_append,codeOut,pulse_at,output_sign,map_smul,mul_smul]
  unfold surfaceOut flat Compact.bitsOut
  rw [unsigned w.size hk (Tail.outSet c le i) (Compact.signed c w) (pair c (vertical s) a)]
  rfl

theorem transition_out (x : Space ((window c).Out h)) :
    eval (transfer a true) (stateOut c le w x) =
      gauge c (vertical s) (residual c h) • keep a (pair c (vertical s) a)
        (Compact.physicalOut c (decoration c) le w hk x) := by
  rw [stateOut,map_sum,Compact.expand_out,map_sum,Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,prepare_out c le w hk,map_smul,map_smul,smul_comm]

end Fourier.Staircase.Port.Phase
