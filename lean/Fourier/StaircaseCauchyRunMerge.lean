import Fourier.StaircaseCauchyRuns

/-!
# Merge model for two independent short profiles

The first bank contributes the low d bits and the second bank the
high d bits of a single unsigned summand. One extra key marks the
end of the common row domain. Its payload is zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open Finset DiagramWindow

inductive Slot (a : Plan)
  | first (i : Fin (a.K-1))
  | second (i : Fin (a.K-1))
  | stop
  | blank

def which (a : Plan) (i : ℕ) : Slot a :=
  if x : i < a.K-1 then .first ⟨i,x⟩
  else if y : i-(a.K-1) < a.K-1 then .second ⟨_,y⟩
  else if i = 2*(a.K-1) then .stop else .blank

def tall {a : Plan} (N : ℕ) (A B : ListAt a) : Slot a → ℕ
  | .first i => (A i).height
  | .second i => (B i).height
  | .stop => N
  | .blank => 0

def weight {a : Plan} (A B : ListAt a) (b : Bool) : Slot a → ℕ
  | .first i => if b then 0 else (A i).width
  | .second i => if b then (B i).width else 0
  | .stop | .blank => 0

def pay {a : Plan} (A B : ListAt a) (i : Slot a) :=
  weight A B false i + 2^a.d * weight A B true i

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B)

def extent (a : Plan) : 2*a.K < 2^Shared.height a := (Rows.endQuery a).isLt

def inject (a : Plan) (b : Bool) (i : Fin (a.K-1)) : Room a :=
  ⟨if b then a.K-1+i else i, by have := extent a; split <;> omega⟩

theorem injective (a : Plan) (b : Bool) : Function.Injective (inject a b) := by
  intro i j eq
  have e := congrArg (@Fin.val (2^Shared.height a)) eq
  cases b <;> simp [inject] at e <;> exact Fin.ext e

theorem first_slot (i : Fin (a.K-1)) : which a (inject a false i) = .first i := by
  simp [which,inject]

theorem second_slot (i : Fin (a.K-1)) : which a (inject a true i) = .second i := by
  simp [which,inject,not_lt_of_ge (Nat.le_add_right _ _)]

theorem stop_slot (a : Plan) : ∃ i : Room a, which a i = .stop := by
  have := extent a
  refine ⟨⟨2*(a.K-1),by omega⟩,?_⟩
  simp [which,show ¬ 2*(a.K-1) < a.K-1 by omega,show ¬ 2*(a.K-1)-(a.K-1) < a.K-1 by omega]

theorem zero_slot (A B : ListAt a) (b : Bool) (i : Room a) (off : i ∉ Set.range (inject a b)) :
    weight A B b (which a i) = 0 := by
  unfold which
  split
  · next x =>
    cases b with
    | false => exact (off ⟨⟨i,x⟩,Fin.ext rfl⟩).elim
    | true => rfl
  · next x =>
    split
    · next y =>
      cases b with
      | false => rfl
      | true =>
        have e : inject a true ⟨_,y⟩ = i := by
          apply Fin.ext
          simp [inject,Nat.add_sub_of_le (not_lt.mp x)]
        exact (off ⟨_,e⟩).elim
    · split <;> rfl

include ha hb in
theorem packed (j : ℕ) :
    ∑ i : Room a, (if j < tall (R.card+S.card) A B (which a i) then pay A B (which a i) else 0) =
      R.rowLen j + 2^a.d * S.rowLen j := by
  let f (b : Bool) (i : Room a) :=
    if j < tall (R.card+S.card) A B (which a i) then weight A B b (which a i) else 0
  have off (b : Bool) (i : Room a) (e : i ∉ Set.range (inject a b)) : f b i = 0 := by
    simp [f,zero_slot A B b i e]
  have x : R.rowLen j = ∑ i, f false i := by
    rw [ha.rows]
    exact Fintype.sum_of_injective _ (injective a false) _ _ (off false)
      (fun i => by simp [f,first_slot,tall,weight])
  have y : S.rowLen j = ∑ i, f true i := by
    rw [hb.rows]
    exact Fintype.sum_of_injective _ (injective a true) _ _ (off true)
      (fun i => by simp [f,second_slot,tall,weight])
  rw [x,y,mul_sum,← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold f pay
  split <;> simp

include ha hb in
theorem bounds (i : Slot a) : tall (R.card+S.card) A B i ≤ R.card+S.card ∧
    weight A B false i ≤ R.card ∧ weight A B true i ≤ S.card := by
  cases i with
  | first j =>
    have := ha.small j
    simp [tall,weight]
    omega
  | second j =>
    have := hb.small j
    simp [tall,weight]
    omega
  | stop | blank => simp [tall,weight]

end Runs
end Cuts
end Fourier.Staircase.Cauchy
