import Fourier.StaircasePortCell

/-!
# A single public word on both exterior mask registers

The complete numerical synthesis error comes from the compact walk.
The port conversions contribute to the gate count but are exact.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Port.Phase
open CliffordT DiagramWindow Exterior Cauchy Strip

variable (a : FiniteExterior.Plan) (K : Synthesis.Routine)

def word : Circuit (wires a) :=
  transfer a false ++ wrap a (Compact.word a K) ++ reverse (transfer a true)

include K in
theorem qubits : wires a ≤ 10^30*a.K*a.D^5 := by
  have e : a.K ≤ a.K*a.D^5 := Nat.le_mul_of_pos_right _ (Nat.pow_pos a.size_pos)
  have h := a.positive
  rw [wires,base,spare,aux]
  linarith only [e,h,(Compact.resource a K).1]

theorem length : (word a K).length ≤ 10^38*(K.factor+1)*a.K*a.D^7 := by
  rw [word,List.length_append,List.length_append,reverse_length,wrap_length]
  have le : a.K*a.D^3 ≤ (K.factor+1)*a.K*a.D^7 :=
    Nat.mul_le_mul (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))
      (Nat.pow_le_pow_right a.size_pos (by decide))
  linarith only [le,(Compact.resource a K).2,cost_transfer a true,cost_transfer a false,
    Nat.zero_le (a.K*a.D^3)]

variable {a} {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

include hk in
theorem norm (x : Space ((window c).In h)) : ‖stateIn c le w x‖ = ‖x‖ := by
  rw [← (eval (transfer a false)).norm_map,transition_in c le w hk,norm_smul,
    gauge_norm,one_mul,LinearIsometry.norm_map,Compact.physicalIn_norm]

include hk in
theorem action (x : Space ((window c).In h)) :
    dist (eval (word a K) (stateIn c le w x))
      (stateOut c le w ((Sweep.Marks.core c h (decoration c)).toEuclideanLin x)) ≤
        tol a.r * ‖x‖ := by
  rw [word,eval_append,eval_reverse,← (eval (transfer a true)).isometry.dist_eq
    ((eval (transfer a true)).symm _) _,LinearIsometryEquiv.apply_symm_apply,eval_append,
    transition_in c le w hk,transition_out c le w hk,map_smul,wrap_run,dist_eq_norm_sub,
    ← smul_sub,norm_smul,gauge_norm,one_mul,← map_sub,LinearIsometry.norm_map]
  exact (dist_eq_norm_sub _ _).symm.trans_le (Compact.concrete c (decoration c) le w hk K x)

end Fourier.Staircase.Port.Phase
