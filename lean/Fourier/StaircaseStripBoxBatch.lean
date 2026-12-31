import Fourier.StaircaseStripBoxPorts

/-!
# One fixed word converting all reserved strip positions

The selected slots can be any public list without repetition. All other
slots of the two tapes may contain arbitrary data.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box.Array
open CliffordT CliffordT.Boolean

variable {h w m n k : ℕ} (C : Circuit (n+w+k+m))

def run (l : List (Fin h)) : Circuit (width n k h w m) :=
  l.flatMap fun i => place (slot n k w m i) C

theorem length (l : List (Fin h)) : (run C l).length = l.length*C.length := by
  induction l with
  | nil => simp [run]
  | cons i l ih =>
    rw [run,List.flatMap_cons,List.length_append,place_length,List.length_cons,Nat.succ_mul,
      add_comm,← ih]; rfl

theorem action (l : List (Fin h)) (nd : l.Nodup) (x : Bits n) (u u' : Fin h → Bits w)
    (v v' : Fin h → Bits m)
    (local_ok : ∀ i ∈ l, eval C
      (EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x (u i)) (v i))) =
      EuclideanSpace.basisFun _ ℂ (layout k (Fin.append x (u' i)) (v' i)))
    (off : ∀ i ∉ l, u i = u' i ∧ v i = v' i) :
    eval (run C l) (EuclideanSpace.basisFun _ ℂ (state k x u v)) =
      EuclideanSpace.basisFun _ ℂ (state k x u' v') := by
  induction l generalizing u v with
  | nil =>
    have hu : u = u' := funext fun i => (off i (by simp)).1
    have hv : v = v' := funext fun i => (off i (by simp)).2
    simp [run,hu,hv]
  | cons i l ih =>
    let s := Function.update u i (u' i)
    let t := Function.update v i (v' i)
    have step : eval (place (slot n k w m i) C) (EuclideanSpace.basisFun _ ℂ (state k x u v)) =
        EuclideanSpace.basisFun _ ℂ (state k x s t) := by
      apply place_basis
      · exact outside _ _ _ _ _ _ (fun _ a => (Function.update_of_ne a _ _).symm)
          (fun _ a => (Function.update_of_ne a _ _).symm)
      · rw [slice,slice,show s i = _ from Function.update_self _ _ _,show t i = _ from Function.update_self _ _ _]
        exact local_ok i List.mem_cons_self
    obtain ⟨miss,tail⟩ := List.nodup_cons.mp nd
    change eval (place (slot n k w m i) C ++ run C l) _ = _
    rw [eval_append,step]
    apply ih tail s t
    · intro j hj
      have ne : j ≠ i := fun e => miss (e ▸ hj)
      simpa [s,t,ne] using local_ok j (List.mem_cons_of_mem _ hj)
    · intro j hj
      by_cases e : j = i
      · subst j; simp [s,t]
      · simpa [s,t,e] using off j (by simp [e,hj])

end Fourier.Staircase.Peel.Box.Array
