import Fourier.GridSweep

/-!
# The prefix of a singleton column

The last tag passes through unchanged. On every other tag the last
tableau edge selects a smaller one-box transform, retaining its predecessor
as the direct-sum label. The formulas below give the entries and both
orthogonality identities on the full tagged space.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.Young.Grid.Column
open Contents OneBox

variable {n : ℕ} (μ : Shape (n+1))

abbrev Mid := Tableau μ ⊕ (Σ a : Down μ, Destination a.val)

private def oldColumn (D : ∀ τ : Shape n, Matrix (Destination τ) (Source τ) ℂ)
    (u : Mid μ) (i : Fin (n+1)) (x : Σ a : Down μ, Tableau a.val) : ℂ :=
  ∑ b : Destination x.1.val, if u = Sum.inr ⟨x.1, b⟩ then D x.1.val b (i, x.2) else 0

/-- Multiplex the supplied smaller columns, keeping the new match separate. -/
def frontWith (D : ∀ τ : Shape n, Matrix (Destination τ) (Source τ) ℂ) :
    Matrix (Mid μ) (Source μ) ℂ :=
  Matrix.of fun u v => Fin.lastCases (if u = Sum.inl v.2 then 1 else 0)
    (fun i => oldColumn μ D u i ((splitTableau μ).symm v.2)) v.1

def front := frontWith μ OneBox.matrix

theorem front_last (u : Mid μ) (P : Tableau μ) :
    front μ u (Fin.last (n+1), P) = if u = Sum.inl P then 1 else 0 := by
  simp only [front, frontWith, Matrix.of_apply, Fin.lastCases_last]

theorem front_old (u : Mid μ) (a : Down μ) (i : Fin (n+1)) (P : Tableau a.val) :
    front μ u (i.castSucc, addLast a.property P) =
      ∑ b : Destination a.val, if u = Sum.inr ⟨a,b⟩ then matrix a.val b (i,P) else 0 := by
  have he : (splitTableau μ).symm (addLast a.property P) = ⟨a,P⟩ :=
    (splitTableau μ).symm_apply_apply ⟨a,P⟩
  simp only [front, frontWith, Matrix.of_apply, Fin.lastCases_castSucc]
  rw [he]
  rfl

private theorem old_dot (a : Down μ) (i : Fin (n+1)) (P : Tableau a.val)
    (f : Mid μ → ℂ) :
    (∑ u, conj (front μ u (i.castSucc, addLast a.property P)) * f u) =
      ∑ b : Destination a.val, conj (matrix a.val b (i, P)) * f (Sum.inr ⟨a, b⟩) := by
  simp only [front_old, map_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp [apply_ite (conj : ℂ →+* ℂ), ite_mul]

private theorem addLast_separate (a d : Down μ) (hne : a ≠ d)
    (P : Tableau a.val) (Q : Tableau d.val) :
    addLast a.property P ≠ addLast d.property Q := by
  intro he
  have eq : (⟨a,P⟩ : Σ x : Down μ, Tableau x.val) = ⟨d,Q⟩ :=
    (splitTableau μ).injective he
  exact hne (congrArg Sigma.fst eq)

private theorem old_cross (a d : Down μ) (i j : Fin (n+1))
    (P : Tableau a.val) (Q : Tableau d.val) :
    (∑ b : Destination a.val, conj (matrix a.val b (i, P)) *
      front μ (Sum.inr ⟨a,b⟩) (j.castSucc, addLast d.property Q)) =
      if (i.castSucc, addLast a.property P) = (j.castSucc, addLast d.property Q)
      then 1 else 0 := by
  by_cases he : a = d
  · subst d
    have hh (b : Destination a.val) :
        front μ (Sum.inr ⟨a,b⟩) (j.castSucc, addLast a.property Q) = matrix a.val b (j,Q) := by
      rw [front_old]
      simp
    have hc := congrArg (fun M => M (i,P) (j,Q)) (OneBox.columns a.val)
    simp only [Matrix.mul_apply, Matrix.one_apply, Matrix.conjTranspose_apply, Complex.star_def] at hc
    simp only [hh, hc, Prod.mk.injEq, Fin.castSucc_inj, (addLast_injective a.property).eq_iff]
  · have hz (b : Destination a.val) :
        front μ (Sum.inr ⟨a,b⟩) (j.castSucc, addLast d.property Q) = 0 := by
      rw [front_old]
      refine Finset.sum_eq_zero fun c _ => if_neg ?_
      exact fun h => he (congrArg Sigma.fst (Sum.inr.inj h))
    simp [hz, addLast_separate μ a d he P Q]

theorem front_columns : (front μ)ᴴ * front μ = 1 := by
  ext ⟨i,P⟩ ⟨j,Q⟩
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [Matrix.conjTranspose_apply, Complex.star_def]
  cases i using Fin.lastCases with
  | last =>
    cases j using Fin.lastCases with
    | last => simp [front_last, apply_ite (conj : ℂ →+* ℂ), @eq_comm _ Q P]
    | cast j =>
      obtain ⟨⟨a,Q⟩,rfl⟩ := (splitTableau μ).surjective Q
      change (∑ u, conj (front μ u (Fin.last (n+1), P)) *
        front μ u (j.castSucc, addLast a.property Q)) = _
      simp [front_last, front_old, apply_ite (conj : ℂ →+* ℂ), ite_mul,
        Ne.symm j.castSucc_ne_last]
  | cast i =>
    obtain ⟨⟨a,P⟩,rfl⟩ := (splitTableau μ).surjective P
    change (∑ u, conj (front μ u (i.castSucc, addLast a.property P)) *
      front μ u (j,Q)) = _
    rw [old_dot μ a i P (fun u => front μ u (j,Q))]
    cases j using Fin.lastCases with
    | last => simp [front_last, i.castSucc_ne_last]
    | cast j =>
      obtain ⟨⟨d,Q⟩,rfl⟩ := (splitTableau μ).surjective Q
      exact old_cross μ a d i j P Q

theorem mid_size : Fintype.card (Mid μ) = Fintype.card (Source μ) := by
  have hT := Fintype.card_congr (splitTableau μ)
  rw [Fintype.card_sigma] at hT
  rw [Fintype.card_sum, Fintype.card_sigma, Fintype.card_prod, Fintype.card_fin]
  simp_rw [OneBox.size, Fintype.card_prod, Fintype.card_fin]
  rw [← Finset.mul_sum, hT, Nat.succ_mul (n+1), add_comm]

theorem front_rows : front μ * (front μ)ᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq (Mid μ) (Source μ) ℂ (mid_size μ)).mpr (front_columns μ)

end Fourier.Young.Grid.Column
