import Fourier.StaircaseCauchyCoin

/-!
# Prefix walk on the enabled sector

The ideal state after each digit consists of a tree amplitude times
a coefficient independent of the partner field. Each step preserves
its norm. Only the occupied columns need correct digit angles.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect

variable {a : Plan} {n h g m k c : ℕ} {Z T : Type} [Fintype Z]
    (tree : Tree n (a.d+1) Z) (F : Bits n → ℂ)

def stage (j : ℕ) : State n := WithLp.toLp 2 fun x => (tree.amplitude j x:ℂ) * F x

def clean : State n := WithLp.toLp 2 fun x => (tree.initial x:ℂ) * F x

theorem base : stage tree F (a.d+1) = clean tree F := by
  ext x
  exact congrArg (fun t : ℝ => (t:ℂ)*F x) (tree.start x)

variable (stable : ∀ x i, F (CliffordT.flip (tree.wire i) x) = F x)

include stable in
theorem tree_step (i : Fin (a.d+1)) :
    (coin (tree.wire i) (tree.theta i)).toEuclideanLin (stage tree F (i.val+1)) =
      stage tree F i.val := by
  ext x
  rw [coin_row,flip_self,show tree.theta i (CliffordT.flip (tree.wire i) x) =
    tree.theta i x by rw [tree.flip_as_update,tree.theta_update]]
  simp only [stage,WithLp.ofLp_toLp,stable]
  rw [← tree.telescope i x (F x)]
  cases x (tree.wire i) <;> simp [off]

theorem tree_iso (i : Fin (a.d+1)) :
    (coin (tree.wire i) (tree.theta i))ᴴ * (coin (tree.wire i) (tree.theta i)) = 1 :=
  coin_columns _ _ (fun x => by rw [tree.flip_as_update,tree.theta_update])

include stable in
theorem stage_norm (j : ℕ) (hj : j ≤ a.d+1) :
    ‖stage tree F j‖ = ‖clean tree F‖ := by
  induction hj using Nat.decreasingInduction with
  | self => rw [base]
  | of_succ j hj ih =>
    rw [← tree_step tree F stable ⟨j,hj⟩,norm_of_columns (tree_iso _ _)]
    exact ih

variable (A : Layer m c k h a.d a.R g) (r : Route n a.d g)
    (D : T → Dictionary h a.d) (P : Dictionary h a.d) (t : T)
    (cert : Lane.Certified a r (D t) P A.side tree)
    (enabled : ∀ x, F x ≠ 0 → x r.enabled = !(Lane.failure a r (D t) P A.side x))

def tail (j : ℕ) := chain (A.kernel a r D) ((List.finRange (a.d+1)).drop j) t

theorem tail_step (i : Fin (a.d+1)) :
    tail A r D t i.val = A.kernel a r D i t * tail A r D t (i.val+1) := by
  have h : i.val < (List.finRange (a.d+1)).length := by rw [List.length_finRange]; exact i.isLt
  have e : (List.finRange (a.d+1))[i.val] = i := List.getElem_finRange h
  rw [tail,tail,List.drop_eq_getElem_cons h,e,chain]

include stable cert enabled in
theorem tail_error (j : ℕ) (hj : j ≤ a.d+1) :
    dist ((tail A r D t j).toEuclideanLin (clean tree F)) (stage tree F j) ≤
      ((a.d+1-j:ℕ):ℝ)*Fmm.Gate.allowance a*‖clean tree F‖ := by
  induction hj using Nat.decreasingInduction with
  | self =>
    rw [tail,List.drop_eq_nil_of_le (by simp),chain,base]
    simp
  | of_succ j hj ih =>
    let i : Fin (a.d+1) := ⟨j,hj⟩
    have err := digit_error (a := a) (tree.wire i) (A.angle a r D i t) (tree.theta i)
      (stage tree F (j+1)) (fun x hx => cert.close x
        (enabled x (fun e => hx (by simp [stage,e]))) i)
    rw [tree_step tree F stable i,stage_norm tree F stable _ hj,cert.wire] at err
    change dist ((tail A r D t i.val).toEuclideanLin _) (stage tree F i.val) ≤ _
    rw [tail_step,apply_mul]
    refine (dist_triangle _ ((A.kernel a r D i t).toEuclideanLin (stage tree F (j+1))) _).trans ?_
    rw [dist_eq_norm_sub,← map_sub,norm_of_columns (A.columns a r D i t),← dist_eq_norm_sub]
    refine (add_le_add ih err).trans ?_
    rw [show a.d+1-j = a.d+1-(j+1)+1 by omega,Nat.cast_add,Nat.cast_one]
    exact le_of_eq (by ring)

include stable cert enabled in
theorem prefix_error :
    dist ((A.walk a r D t).toEuclideanLin (clean tree F)) (stage tree F 0) ≤
      ((a.d:ℝ)+1)*Fmm.Gate.allowance a*‖clean tree F‖ := by
  have e := tail_error tree F stable A r D P t cert enabled 0 (Nat.zero_le _)
  rw [tail,List.drop_zero,Nat.sub_zero,Nat.cast_add,Nat.cast_one] at e
  exact e

end Fourier.Staircase.Cauchy
