import Fourier.StaircaseCauchyMove

/-!
# Multiplicities after combining the signed changes with a run cache

At a positive height k, subtract the updated row equation at k from
the equation at k−1. All other records cancel. The residue obtained
by a segmented addition is therefore the exact new multiplicity.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move
open Finset
def depth (a : Plan) := Shared.height a+1
def bins (a : Plan) := 2^depth a
abbrev Lane (a : Plan) := Fin (bins a)

theorem capacity (a : Plan) : 3*a.K ≤ bins a ∧ bins a ≤ 8*a.K := by
  have := Shared.capacity a
  rw [bins,depth,pow_succ]
  omega

abbrev InputSlot (a : Plan) := Fin (a.K-1) ⊕ Fin (2*a.K)
def position (a : Plan) : InputSlot a ≃ Fin ((a.K-1)+2*a.K) := finSumFinEquiv
def embed (a : Plan) (i : InputSlot a) : Lane a :=
  (position a i).castLE (by have := (capacity a).1; omega)

def select (a : Plan) (j : ℕ) : Option (InputSlot a) :=
  if e : j < (a.K-1)+2*a.K then some ((position a).symm ⟨_,e⟩) else none

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a}

def combined (A : ListAt a) (P : Changes a) (j : Lane a) :=
  (select a j.val).elim (Run.mk 0 0) (Sum.elim A P)

theorem full (A : ListAt a) (P : Changes a) (f : Run → ℕ) (z : f ⟨0,0⟩ = 0) :
    ∑ j, f (combined A P j) = (∑ i, f (A i)) + ∑ i, f (P i) := by
  have inj : Function.Injective (embed a) := fun i j h =>
    (position a).injective (Fin.ext (congrArg (@Fin.val (bins a)) h))
  symm
  refine (Fintype.sum_sum_type (fun i : InputSlot a => f (Sum.elim A P i))).symm.trans ?_
  refine Fintype.sum_of_injective _ inj _ _ ?_ ?_
  · intro i e
    have ne : ¬ i.val < (a.K-1)+2*a.K := by
      intro h
      apply e
      refine ⟨(position a).symm ⟨_,h⟩,?_⟩
      apply Fin.ext
      simp [embed]
    simp [combined,select,ne,z]
  · intro i
    simp [combined,select,embed]

def bucket {n : ℕ} (C : Fin n → Run) (k : ℕ) :=
  ∑ i, if (C i).height = k then (C i).width else 0

theorem step {n : ℕ} (C : Fin n → Run) (j : ℕ) :
    above C j = bucket C (j+1) + above C (j+1) := by
  rw [above,bucket,above,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  split <;> split <;> split <;> omega

def drop (E : YoungDiagram) (k : ℕ) := E.rowLen (k-1) - E.rowLen k

variable (ha : Describes a D A) (hp : Delta a D E P) (he : E.card < 2^a.d)

include ha hp in
theorem total (π : Equiv.Perm (Lane a)) (j : ℕ) :
    above (combined A P ∘ π) j ≡ E.rowLen j [MOD 2^a.d] := by
  have e : above (combined A P ∘ π) j = above (combined A P) j :=
    Equiv.sum_comp π (fun k => if j < (combined A P k).height then (combined A P k).width else 0)
  rw [e,above,full A P (fun r => if j < r.height then r.width else 0) (by simp),← ha.rows]
  exact hp.rows j

include ha hp he in
theorem updated (π : Equiv.Perm (Lane a)) {k : ℕ} (pos : 0 < k) :
    bucket (combined A P ∘ π) k % 2^a.d = drop E k := by
  cases k with
  | zero => omega
  | succ j =>
    have e := total ha hp π j
    have f := total ha hp π (j+1)
    have t : E.rowLen j = drop E (j+1) + E.rowLen (j+1) := by
      rw [drop,Nat.add_sub_cancel,Nat.sub_add_cancel (E.rowLen_anti _ _ (by omega))]
    rw [step,t] at e
    have eq := Nat.ModEq.add_right_cancel f e
    have le : drop E (j+1) < 2^a.d :=
      (Nat.sub_le _ _).trans_lt ((row_bound E _).trans_lt he)
    exact (show _ % _ = _ % _ from eq).trans (Nat.mod_eq_of_lt le)

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
