import Fourier.Exterior
import Mathlib.Data.Finset.Sum
import Mathlib.Data.Matrix.Block

/-!
# Removing occupied identity wires from exterior powers

The saturated h-subsets in the original order are in bijection with
degree h minus the number of forced wires on the free alphabet.
Keep the row and column shuffle phases separate. Order the forced block once
and use the same ranks on the two sides.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Split
open Equiv Finset

variable {A B F : Type} [Fintype F] {h k : ℕ} (e : (F ⊕ A) ≃ B)

abbrev Full (e : (F ⊕ A) ≃ B) (h : ℕ) :=
  {P : Basis B h // ∀ i, e (.inl i) ∈ P.val}

def pull (P : Full e h) := P.val.val.map e.symm.toEmbedding

omit [Fintype F] in
theorem pull_mem (P : Full e h) (i : F ⊕ A) : i ∈ pull e P ↔ e i ∈ P.val.val := by
  simp [pull]

theorem left_full (P : Full e h) : (pull e P).toLeft = univ := by
  ext i
  rw [mem_toLeft,pull_mem]
  exact iff_of_true (P.property i) (mem_univ i)

theorem degree (P : Full e h) : h = Fintype.card F + (pull e P).toRight.card := by
  have h' := card_toLeft_add_card_toRight (u := pull e P)
  rw [left_full,card_univ] at h'
  exact (by simpa [pull,P.val.property] using h'.symm)

theorem fits (P : Full e h) : Fintype.card F ≤ h := by
  have := degree e P
  omega

def strip (P : Full e h) : Basis A (h-Fintype.card F) :=
  ⟨(pull e P).toRight,by have := degree e P; omega⟩

theorem strip_mem (P : Full e h) (i : A) : i ∈ (strip e P).val ↔ e (.inr i) ∈ P.val.val :=
  mem_toRight.trans (pull_mem e P _)

def insertAll (le : Fintype.card F ≤ h) (P : Basis A (h-Fintype.card F)) : Full e h :=
  ⟨⟨((univ : Finset F).disjSum P.val).map e.toEmbedding, by
    rw [card_map,card_disjSum,card_univ,P.property,Nat.add_sub_of_le le]⟩,
    fun i => mem_map.mpr ⟨.inl i, by simp, rfl⟩⟩

theorem insert_mem (le : Fintype.card F ≤ h) (P : Basis A (h-Fintype.card F)) (i : A) :
    e (.inr i) ∈ (insertAll e le P).val.val ↔ i ∈ P.val := by
  simp [insertAll]

def equiv (le : Fintype.card F ≤ h) : Full e h ≃ Basis A (h-Fintype.card F) where
  toFun := strip e
  invFun := insertAll e le
  left_inv P := by
    apply Subtype.ext
    apply Subtype.ext
    ext b
    obtain ⟨i,rfl⟩ := e.surjective b
    cases i with
    | inl i => exact iff_of_true ((insertAll e le _).property i) (P.property i)
    | inr i => exact (insert_mem e le _ i).trans (strip_mem e P i)
  right_inv P := Subtype.ext (Finset.ext fun i =>
    (strip_mem e (insertAll e le P) i).trans (insert_mem e le P i))

variable [LinearOrder A] [LinearOrder B]

def splitWord (P : Full e h) : F ⊕ Fin (h-Fintype.card F) → B :=
  Sum.elim (fun f => e (.inl f)) (fun i => e (.inr (word (strip e P) i)))

omit [LinearOrder B] in
theorem word_inj (P : Full e h) : Function.Injective (splitWord e P) := by
  rintro (i|i) (j|j) eq <;> apply e.injective at eq
  · exact congrArg Sum.inl (Sum.inl.inj eq)
  · cases eq
  · cases eq
  · exact congrArg Sum.inr (((strip e P).val.orderEmbOfFin (strip e P).property).injective
      (Sum.inr.inj eq))

omit [LinearOrder B] in
theorem split_mem (P : Full e h) (i : F ⊕ Fin (h-Fintype.card F)) :
    splitWord e P i ∈ P.val.val := by
  cases i with
  | inl f => exact P.property f
  | inr j =>
    exact (strip_mem e P _).mp ((strip e P).val.orderEmbOfFin_mem (strip e P).property j)

variable [LinearOrder F]

def positions {F : Type} [Fintype F] [LinearOrder F] (le : Fintype.card F ≤ h) :
    (F ⊕ Fin (h-Fintype.card F)) ≃ Fin h :=
  ((Equiv.sumCongr (Fintype.orderIsoFinOfCardEq F rfl).symm.toEquiv
    (Equiv.refl _)).trans finSumFinEquiv).trans (finCongr (Nat.add_sub_of_le le))

theorem shuffle_exists (P : Full e h) :
    ∃ σ : Perm (Fin h), ∀ i, word P.val (σ (positions (fits e P) i)) = splitWord e P i := by
  let J := positions (fits e P)
  let v := splitWord e P ∘ J.symm
  have hv := (word_inj e P).comp J.symm.injective
  obtain ⟨Q,σ,eq⟩ := exists_reorder v hv
  have eqP : Q = P.val := by
    apply Subtype.ext
    apply eq_of_subset_of_card_le _ (by rw [Q.property,P.val.property])
    rw [← reorder_image Q σ,← eq]
    intro b hb
    obtain ⟨i,_,rfl⟩ := mem_image.mp hb
    exact split_mem e P _
  subst Q
  refine ⟨σ, fun i => ?_⟩
  have eq' := (congrFun eq (J i)).symm
  rw [show v (J i) = splitWord e P i by simp [v]] at eq'
  exact eq'

def shuffle (P : Full e h) := (shuffle_exists e P).choose

theorem shuffle_at (P : Full e h) (i : F ⊕ Fin (h-Fintype.card F)) :
    word P.val (shuffle e P (positions (fits e P) i)) = splitWord e P i :=
  (shuffle_exists e P).choose_spec i

end Fourier.Exterior.Split
