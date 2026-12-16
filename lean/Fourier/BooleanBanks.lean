import Fourier.PlacedColumn

/-!
# Jobs with separate output blocks and a shared clean tape

A job reads the common input, computes into a work area shared by all
jobs, XORs just its own output, and restores that area. Placement
therefore charges the width of one answer per job regardless of the
size of the complete output bank.
-/

namespace Fourier.CliffordT.Boolean.Bank
open Reversible
variable {n m r c : ℕ}

def flatten (y : Fin m → Bits r) : Bits (m*r) := fun i =>
  let j := finProdFinEquiv.symm i
  y j.1 j.2

theorem flatten_at (y : Fin m → Bits r) (i : Fin m) (j : Fin r) :
    flatten y (finProdFinEquiv (i,j)) = y i j := by simp [flatten]

def slot (t r : ℕ) (i : Fin m) : Fin (t+r) ↪ Fin (t+m*r) where
  toFun := Fin.addCases (fun j => j.castAdd (m*r))
    (fun j => Fin.natAdd t (finProdFinEquiv (i,j)))
  inj' := by
    intro a b h
    cases a using Fin.addCases <;> cases b using Fin.addCases <;>
      simp only [Fin.addCases_left,Fin.addCases_right] at h
    · exact congrArg (Fin.castAdd _) (Fin.castAdd_injective _ _ h)
    · simp only [Fin.ext_iff,Fin.val_castAdd,Fin.val_natAdd] at h; omega
    · simp only [Fin.ext_iff,Fin.val_castAdd,Fin.val_natAdd] at h; omega
    · have hh := finProdFinEquiv.injective (Fin.natAdd_injective _ _ h)
      exact congrArg (Fin.natAdd _) (Prod.mk.inj hh).2

theorem slot_left (t r : ℕ) (i : Fin m) (j : Fin t) :
    slot t r i (j.castAdd r) = j.castAdd (m*r) := by simp [slot]

theorem slot_right (t r : ℕ) (i : Fin m) (j : Fin r) :
    slot t r i (Fin.natAdd t j) = Fin.natAdd t (finProdFinEquiv (i,j)) := by simp [slot]

def state (c : ℕ) (x : Bits n) (y : Fin m → Bits r) := layout c x (flatten y)

theorem state_left (x : Bits n) (y : Fin m → Bits r) (j : Fin (n+c)) :
    state c x y (j.castAdd (m*r)) = if h : j.val < n then x ⟨j,h⟩ else false := by
  simp [state,layout,j.isLt.not_ge]

theorem state_right (x : Bits n) (y : Fin m → Bits r) (i : Fin m) (j : Fin r) :
    state c x y (Fin.natAdd (n+c) (finProdFinEquiv (i,j))) = y i j :=
  (layout_output x (flatten y) _).trans (flatten_at _ _ _)

theorem restriction (x : Bits n) (y : Fin m → Bits r) (i : Fin m) :
    state c x y ∘ slot (n+c) r i = layout c x (y i) := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    rw [Function.comp_apply,slot_left,state_left]
    simp [layout,j.isLt.not_ge]
  | right j =>
    rw [Function.comp_apply,slot_right,state_right]
    exact (layout_output _ _ _).symm

theorem outside (x : Bits n) (y z : Fin m → Bits r) (i : Fin m)
    (same : ∀ j ≠ i, y j = z j) :
    SameOutside (slot (n+c) r i) (state c x y) (state c x z) := by
  intro j hj
  cases j using Fin.addCases with
  | left j => rw [state_left,state_left]
  | right j =>
    obtain ⟨⟨a,b⟩,rfl⟩ := finProdFinEquiv.surjective j
    have ne : a ≠ i := by
      rintro rfl
      exact hj ⟨Fin.natAdd (n+c) b,slot_right _ _ _ _⟩
    rw [state_right,state_right,same _ ne]

variable (J : Fin m → Job n r) (fit : ∀ i, (J i).size ≤ c)

def localWord (i : Fin m) : Circuit (n+c+m*r) :=
  place (slot (n+c) r i) (lower ((J i).program.oracle (fit i) (J i).output))

def answer (x : Bits n) (y : Fin m → Bits r) (i : Fin m) :=
  (J i).program.addAnswer (J i).output x (y i)

theorem local_action (x : Bits n) (y : Fin m → Bits r) (i : Fin m) :
    eval (localWord J fit i) (EuclideanSpace.basisFun _ ℂ (state c x y)) =
      EuclideanSpace.basisFun _ ℂ
        (state c x (Function.update y i (answer J x y i))) := by
  apply place_basis
  · exact outside _ _ _ _ (fun _ h => (Function.update_of_ne h _ _).symm)
  · rw [restriction,restriction,Function.update_self]
    exact Program.oracle_basis _ _ _ _ _

def compile (l : List (Fin m)) : Circuit (n+c+m*r) := l.flatMap (localWord J fit)

theorem price (l : List (Fin m)) : (compile J fit l).length ≤ l.length*(30*c+r) := by
  induction l with
  | nil => simp [compile]
  | cons i l ih =>
    change (localWord J fit i ++ compile J fit l).length ≤ _
    rw [List.length_append,List.length_cons,Nat.succ_mul,add_comm (_ * _)]
    apply Nat.add_le_add _ ih
    rw [localWord,place_length]
    exact (Program.oracle_gates_le _ _ _).trans (by have := fit i; omega)

theorem run (x : Bits n) (y : Fin m → Bits r) (l : List (Fin m)) (nd : l.Nodup) :
    eval (compile J fit l) (EuclideanSpace.basisFun _ ℂ (state c x y)) =
      EuclideanSpace.basisFun _ ℂ
        (state c x (fun i => if i ∈ l then answer J x y i else y i)) := by
  induction l generalizing y with
  | nil => simp [compile]
  | cons i l ih =>
    obtain ⟨hi,ht⟩ := List.nodup_cons.mp nd
    change eval (localWord J fit i ++ compile J fit l) _ = _
    rw [eval_append,local_action,ih _ ht]
    congr 2
    funext j
    by_cases e : j = i
    · subst j
      simp [hi]
    · simp [e,answer]

def circuit := compile J fit (List.finRange m)

theorem gates : (circuit J fit).length ≤ m*(30*c+r) := by
  simpa [circuit] using price J fit (List.finRange m)

theorem clean (x : Bits n) (y : Fin m → Bits r) :
    eval (circuit J fit) (EuclideanSpace.basisFun _ ℂ (state c x y)) =
      EuclideanSpace.basisFun _ ℂ (state c x (answer J x y)) := by
  simpa [circuit] using run J fit x y (List.finRange m) (List.nodup_finRange _)

end Fourier.CliffordT.Boolean.Bank
