import Fourier.GridTransfer

/-!
# The local interlacing block and the sign of a detour

Expand the row inner product of one-box induction according to the last
box of the input tableau. On each predecessor sector the inner sum is
a smaller induction row norm. This gives orthogonality of the local
Cauchy matrix, including its star column, without a hook formula.
For distinct side shapes only one predecessor can contribute, so the
same calculation fixes the magnitude of the detour coefficient.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.Young.Grid
open Contents

variable {n : ℕ}
abbrev Down (μ : Shape (n+1)) := {τ : Shape n // τ.val ≤ μ.val}
abbrev Up (μ : Shape (n+1)) := {ν : Shape (n+2) // μ.val ≤ ν.val}

def splitTableau (μ : Shape (n+1)) : (Σ a : Down μ, Tableau a.val) ≃ Tableau μ :=
  Equiv.trans (show (Σ a : Down μ, Tableau a.val) ≃ Predecessor μ from
    { toFun := fun ⟨⟨τ,k⟩,P⟩ => ⟨τ,P,k⟩
      invFun := fun ⟨τ,P,k⟩ => ⟨⟨τ,k⟩,P⟩
      left_inv := by rintro ⟨⟨_,_⟩,_⟩; rfl
      right_inv := by rintro ⟨_,_,_⟩; rfl }) (branchEquiv μ)

private theorem row_norm {α : Shape n} {β : Shape (n+1)} (e : α.val ≤ β.val) (Q : Tableau β) :
    (∑ i, ∑ P, oneBox e Q i P * conj (oneBox e Q i P)) = 1 := by
  let a : OneBox.Destination α := ⟨⟨β,e⟩,Q⟩
  have eq := congrArg (fun A => A a a) (OneBox.rows α)
  simpa only [Matrix.mul_apply, Fintype.sum_prod_type, Matrix.conjTranspose_apply,
    Complex.star_def, Matrix.one_apply_eq, OneBox.matrix, Matrix.of_apply, a] using eq

variable {μ σ : Shape (n+1)} {ν ξ : Shape (n+2)}
  (h : μ.val ≤ ν.val) (g : σ.val ≤ ν.val) (h' : μ.val ≤ ξ.val) (g' : σ.val ≤ ξ.val)

/-- A padded input predecessor. Incompatible edges contribute zero. -/
def old (a : Down μ) : ℝ :=
  if l : a.val.val ≤ σ.val then factor a.property h l g (Classical.choice (tableau_nonempty a.val))
  else 0

theorem old_eq (a : Down μ) (l : a.val.val ≤ σ.val) (P : Tableau a.val) :
    old h g a = factor a.property h l g P := by
  rw [old, dif_pos l, factor_eq a.property h l g _ P]

private theorem old_dot (Q : Tableau σ) (a : Down μ) :
    (∑ i : Fin (n+1), ∑ P : Tableau a.val,
      oneBox h (addLast g Q) i.castSucc (addLast a.property P) *
      conj (oneBox h' (addLast g' Q) i.castSucc (addLast a.property P))) =
    ((old h g a * old h' g' a : ℝ) : ℂ) := by
  by_cases l : a.val.val ≤ σ.val
  · have term (i : Fin (n+1)) (P : Tableau a.val) :
        oneBox h (addLast g Q) i.castSucc (addLast a.property P) *
          conj (oneBox h' (addLast g' Q) i.castSucc (addLast a.property P)) =
        ((old h g a * old h' g' a : ℝ) : ℂ) * (oneBox l Q i P * conj (oneBox l Q i P)) := by
      rw [old_entry a.property h l g, old_entry a.property h' l g',
        old_eq h g a l P, old_eq h' g' a l P, map_mul, Complex.conj_ofReal, Complex.ofReal_mul]
      ring
    simp_rw [term, ← Finset.mul_sum, row_norm, mul_one]
  · simp [no_path a.property h g l, old, l]

def star : ℝ := if μ = σ then weight μ ν else 0

private theorem star_dot (Q : Tableau σ) :
    (∑ P : Tableau μ, oneBox h (addLast g Q) (Fin.last (n+1)) P *
      conj (oneBox h' (addLast g' Q) (Fin.last (n+1)) P)) =
        ((star (μ := μ) (σ := σ) (ν := ν) * star (μ := μ) (σ := σ) (ν := ξ) : ℝ) : ℂ) := by
  by_cases he : μ = σ
  · subst σ
    simp [match_entry, (addLast_injective h).eq_iff, (addLast_injective h').eq_iff,
      star, ite_mul]
  · simp [match_entry, addLast_ne g h (Ne.symm he), star, he]

theorem crossing_dot (Q : Tableau σ) :
    (∑ a : Down μ, old h g a * old h' g' a) +
      star (μ := μ) (σ := σ) (ν := ν) * star (μ := μ) (σ := σ) (ν := ξ) =
        if ν = ξ then (1 : ℝ) else 0 := by
  let u : OneBox.Destination μ := ⟨⟨ν,h⟩,addLast g Q⟩
  let v : OneBox.Destination μ := ⟨⟨ξ,h'⟩,addLast g' Q⟩
  have iff : u = v ↔ ν = ξ := by
    refine ⟨fun eq => congrArg (fun z : OneBox.Destination μ => z.1.val) eq, ?_⟩
    rintro rfl
    rfl
  have eq := congrArg (fun A => A u v) (OneBox.rows μ)
  dsimp only at eq
  rw [Matrix.mul_apply, Fintype.sum_prod_type, Matrix.one_apply, if_congr iff rfl rfl,
    Fin.sum_univ_castSucc] at eq
  simp only [Matrix.conjTranspose_apply, Complex.star_def, OneBox.matrix,
    Matrix.of_apply, u, v] at eq
  rw [star_dot] at eq
  have change_order (i : Fin (n+1)) :
      (∑ P : Tableau μ, oneBox h (addLast g Q) i.castSucc P *
        conj (oneBox h' (addLast g' Q) i.castSucc P)) =
      ∑ a : Down μ, ∑ P : Tableau a.val, oneBox h (addLast g Q) i.castSucc (addLast a.property P) *
        conj (oneBox h' (addLast g' Q) i.castSucc (addLast a.property P)) := by
    rw [← Equiv.sum_comp (splitTableau μ), Fintype.sum_sigma]
    rfl
  simp_rw [change_order] at eq
  rw [Finset.sum_comm] at eq
  simp_rw [old_dot] at eq
  apply Complex.ofReal_injective
  rw [Complex.ofReal_add, Complex.ofReal_sum, eq]
  split <;> simp

/-- The star and removable-box columns use the actual Young contents. -/
def cell (μ : Shape (n+1)) : Matrix (Up μ) (Option (Down μ)) ℝ :=
  Matrix.of fun u a => match a with
    | none => weight μ u.val
    | some d => weight μ u.val / weight d.val μ * (edge u.property - edge d.property)⁻¹

theorem old_same (a : Down μ) :
    old h h a = weight μ ν / weight a.val μ * (edge h - edge a.property)⁻¹ := by
  rw [old, dif_pos a.property, diagonal]

theorem cell_rows (μ : Shape (n+1)) : cell μ * (cell μ)ᵀ = 1 := by
  ext u v
  obtain ⟨Q⟩ := tableau_nonempty μ
  rw [Matrix.mul_apply, Matrix.one_apply, Fintype.sum_option, add_comm]
  simpa only [star, ↓reduceIte, old_same, cell, Matrix.of_apply, Matrix.transpose_apply,
    Subtype.val_inj] using crossing_dot u.property u.property v.property v.property Q

theorem cell_columns (μ : Shape (n+1)) : (cell μ)ᵀ * cell μ = 1 := by
  have c : Fintype.card (Up μ) = Fintype.card (Option (Down μ)) := by
    rw [Fintype.card_option]
    exact Corners.diagonal_count μ
  exact (Matrix.mul_eq_one_comm_of_card_eq _ _ ℝ c).mp (cell_rows μ)

private theorem meet_eq (ne : μ ≠ σ) (a : Down μ) (l : a.val.val ≤ σ.val) :
    a.val.val = μ.val ⊓ σ.val := by
  open YoungDiagram in
    have no : ¬ σ.val ≤ μ.val := fun le => ne (Subtype.ext (YoungDiagram.ext
      (Finset.eq_of_subset_of_card_le (cells_subset_iff.mpr le)
        (le_of_eq (μ.property.trans σ.property.symm)))).symm)
    have lt : μ.val ⊓ σ.val < σ.val :=
      lt_of_le_of_ne inf_le_right (fun e => no (e.symm.le.trans inf_le_left))
    have card := (Finset.card_lt_card (cells_ssubset_iff.mpr lt)).trans_eq σ.property
    exact YoungDiagram.ext (Finset.eq_of_subset_of_card_le (cells_subset_iff.mpr
      (le_inf a.property l)) ((Nat.le_of_lt_succ card).trans_eq a.val.property.symm))

/-- The unique detour has coefficient +1, including its phase. -/
theorem detour (ne : μ ≠ σ) (a : Down μ) (l : a.val.val ≤ σ.val) : old h g a = 1 := by
  obtain ⟨Q⟩ := tableau_nonempty σ
  have eq := crossing_dot h g h g Q
  rw [Fintype.sum_eq_single a] at eq
  · simp [star, ne] at eq
    rw [← sq] at eq
    have pos : 0 ≤ old h g a := by
      rw [old, dif_pos l, off_diagonal _ _ _ _ ne]
      apply mul_nonneg (div_nonneg (weight_pos _ _).le (weight_pos _ _).le)
      split
      · exact Real.sqrt_nonneg _
      · exact le_rfl
    exact (sq_eq_one_iff.mp eq).resolve_right (by linarith)
  · intro b hb
    have bad : ¬ b.val.val ≤ σ.val := fun lb =>
      hb (Subtype.ext (Subtype.ext ((meet_eq ne b lb).trans (meet_eq ne a l).symm)))
    simp [old, bad]

end Fourier.Young.Grid
