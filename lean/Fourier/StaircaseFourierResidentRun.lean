import Fourier.StaircaseFourierResident

/-!
# Coherent execution in the presence of stationary workspace

Both children may update the same register. Only the name computation
and the permutation are reversed after the children finish.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}
variable {s D C h : ℕ}
variable {x : Bits n} {es : List (Event m r)} {T : Tree n m r D C k h t}
    {ts : List (Batch n m r D C s k)}
    (U : Instruction r w) (cap : k ≤ m)

theorem tree_run (law : T.Legal x es) (room : 2^h*k ≤ t) (small : t ≤ s)
    (φ : Equiv.Perm (Fin m)) (v : State (m*r+w)) :
    eval (runTree U cap T room small) (store (tape s D C) r w x φ v) =
      store (tape s D C) r w x φ (eval (direct U φ es) v) := by
  induction law generalizing φ v with
  | @leaf x t N label slot addr weight a dec =>
    rw [runTree]
    refine wrap_eval (move φ N small x a.zero) ?_
    rw [act]
    have eq : (front cap).trans ((N.order x a.zero).trans φ).toEmbedding =
        (addr.trans (front N.cap)).trans φ.toEmbedding := by
      apply Function.Embedding.ext
      intro i
      have hi : (N.route x).symm (addr i).val = i.val := a.prescribed addr.injective dec i
      exact congrArg φ (Fin.ext ((congrArg (N.route x) hi).symm.trans
        ((N.route x).apply_symm_apply _)))
    rw [eq,direct,List.flatMap_cons,List.flatMap_nil,List.append_nil]
  | @split x z h t N A l q es fs covered labels _ _ ihl ihr =>
    rw [runTree]
    refine wrap_eval (move φ N small x covered.zero) ?_
    refine wrap_eval (prepare _ A.word labels) ?_
    have next : 2^h*k ≤ 2^(h+1)*k :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))
    rw [eval_append,ihl next (room.trans small),ihr next (room.trans small),
      direct_shift,direct_shift,direct_append,eval_append]

variable (hk : 0 < k) (hs : k ≤ s)

def emit (hk : 0 < k) (hs : k ≤ s) (ts : List (Batch n m r D C s k)) :=
  ts.flatMap fun T => runTree U cap T (span_bounds hk hs).1 le_rfl

theorem run (law : Legal x ts es) (φ : Equiv.Perm (Fin m)) (v : State (m*r+w)) :
    eval (emit U cap hk hs ts) (store (tape s D C) r w x φ v) =
      store (tape s D C) r w x φ (eval (direct U φ es) v) := by
  induction law generalizing v with
  | nil => rfl
  | cons first _ ih =>
    rw [emit,List.flatMap_cons,eval_append,tree_run U cap first,direct_append,eval_append]
    exact ih _

theorem tree_length (law : T.Legal x es) (room : 2^h*k ≤ t) (small : t ≤ s)
    (φ : Equiv.Perm (Fin m)) :
    (runTree U cap T room small).length = T.routing + (direct U φ es).length := by
  induction law generalizing φ with
  | @leaf x t N label slot addr weight a dec =>
    rw [runTree,wrap,List.length_append,List.length_append,reverse_length,extend,
      place_length,place_length,direct,List.flatMap_cons,List.flatMap_nil,List.append_nil,
      place_length,Tree.routing,← N.size small]
    change _ + (U k label).length + _ = _ + (U k label).length
    omega
  | @split x z h t N A l q es fs covered labels _ _ ihl ihr =>
    have next : 2^h*k ≤ 2^(h+1)*k :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))
    rw [runTree,wrap,wrap]
    simp only [List.length_append,reverse_length,extend,place_length,Boolean.onFront_size,
      Tree.routing]
    rw [ihl next (room.trans small) ((N.order x covered.zero).trans φ),
      ihr next (room.trans small) ((N.order x covered.zero).trans φ),direct_shift,
      direct_shift,direct_append,List.length_append,← N.size small]
    omega

theorem length (law : Legal x ts es) (φ : Equiv.Perm (Fin m)) :
    (emit U cap hk hs ts).length = routing ts + (direct U φ es).length := by
  induction law with
  | nil => rfl
  | cons first _ ih =>
    rw [emit,List.flatMap_cons,List.length_append,tree_length U cap first _ _ φ,
      direct_append,List.length_append]
    unfold emit at ih
    rw [ih]
    simp only [routing,List.map_cons,List.sum_cons]
    omega

end Fourier.Staircase.Routing.Resident
