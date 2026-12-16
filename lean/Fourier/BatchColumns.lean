import Fourier.BatchWord
import Fourier.DigitSequence

/-!
# From a one-lane column rule to a joint action

A fixed list visits each lane once after a shared oracle call.
The proof expands only the action, so neither the spectator nor the
other lanes have to start in a product state.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT CliffordT.Rotation
variable {α β T : Type} [Fintype α] [Fintype β] [Fintype T]
    [LinearOrder α] {k q : ℕ}
    {I : (T × (Fin k → α)) ↪ Bits q} {J : (T × (Fin k → β)) ↪ Bits q}

abbrev ket {q : ℕ} (b : Bits q) := EuclideanSpace.basisFun _ ℂ b

theorem from_columns (V : Unitary q) (M : Matrix β α ℂ)
    (h : ∀ t x, V (ket (I (t,x))) =
      ∑ y, tensor k M y x • ket (J (t,y))) (z : Block T k α) :
    V (Code.encode I z) = Code.encode J (action M z) := by
  conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
  conv_rhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr (action M z)]
  simp only [map_sum,map_smul,EuclideanSpace.basisFun_repr,Fintype.sum_prod_type,Code.basis]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [← show ∀ b : Bits q, ket b = EuclideanSpace.basisFun _ ℂ b from fun _ => rfl,
    h,Finset.smul_sum,smul_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro y _
  rw [← Finset.sum_smul]
  congr 1
  change _ = (tensor k M *ᵥ (fiber z t).ofLp) y
  exact Finset.sum_congr rfl fun x _ => mul_comm _ _

variable (M : Matrix α α ℂ)

def partialEntry (l : List (Fin k)) (y x : Fin k → α) : ℂ :=
  ∏ i, if i ∈ l then M (y i) (x i) else if y i = x i then 1 else 0

omit [Fintype α] in
theorem base (x y : Fin k → α) :
    partialEntry M [] y x = if y = x then 1 else 0 := by
  by_cases e : y = x
  · subst y; simp [partialEntry]
  rw [if_neg e]
  obtain ⟨i,h⟩ := Function.ne_iff.mp e
  exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [h])

theorem next (x y : Fin k → α) (l : List (Fin k)) (i : Fin k) (free : i ∉ l) :
    (∑ b, M b (x i) * partialEntry M l y (Function.update x i b)) =
      partialEntry M (i::l) y x := by
  rw [Finset.sum_eq_single (y i)]
  · unfold partialEntry
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i),
      ← Finset.mul_prod_erase _ (fun j => if j ∈ i::l then M (y j) (x j)
        else if y j = x j then 1 else 0) (Finset.mem_univ i)]
    simp only [free,↓reduceIte,Function.update_self,one_mul,List.mem_cons,true_or]
    congr 1
    apply Finset.prod_congr rfl
    intro j hj
    simp [(Finset.mem_erase.mp hj).1]
  · intro b _ hb
    exact mul_eq_zero_of_right _ (Finset.prod_eq_zero (Finset.mem_univ i)
      (by simp [free,Ne.symm hb]))
  · simp

variable (D : Fin k → Unitary q)
    (lane : ∀ t x i, D i (ket (I (t,x))) =
      ∑ b, M b (x i) • ket (I (t,Function.update x i b)))

theorem product_tail (l : List (Fin k)) (i : Fin k) (ψ : State q) :
    Digit.product D (l ++ [i]) ψ = Digit.product D l (D i ψ) := by
  induction l with
  | nil => rfl
  | cons j l ih =>
    change D j (Digit.product D (l ++ [i]) ψ) = D j (Digit.product D l (D i ψ))
    rw [ih]

include lane in
omit [Fintype T] in
theorem partial_run (l : List (Fin k)) (nd : l.Nodup) (t : T) (x : Fin k → α) :
    Digit.product D l.reverse (ket (I (t,x))) =
      ∑ y, partialEntry M l y x • ket (I (t,y)) := by
  induction l generalizing x with
  | nil => simp [base,Digit.product]
  | cons i l ih =>
    obtain ⟨free,nd⟩ := List.nodup_cons.mp nd
    rw [List.reverse_cons,product_tail,lane]
    simp only [map_sum,map_smul,ih nd,Finset.smul_sum,smul_smul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun y _ => by rw [← Finset.sum_smul,next _ _ _ _ _ free]

include lane in
theorem all_lanes (z : Block T k α) :
    Digit.product D (List.finRange k).reverse (Code.encode I z) =
      Code.encode I (action M z) := by
  refine from_columns _ _ (fun t x => ?_) z
  have t := partial_run M D lane _ (List.nodup_finRange k) t x
  simpa only [partialEntry,List.mem_finRange,↓reduceIte,tensor,Matrix.of_apply] using t

end Fourier.Exterior.Batch
