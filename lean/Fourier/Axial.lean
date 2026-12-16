import Fourier.Connectivity
import Mathlib.Tactic.Linarith

/-!
# Axial distances in a standard tableau

Two different cells on a diagonal have at least two entries between them.
This rules out singular denominators in every three-letter calculation.
A forbidden adjacent exchange has distance one in absolute value.
-/

namespace Fourier.Contents.Tableau

variable {n : ℕ} {μ : Shape n} (T : Tableau μ) {i j : Fin n}

private theorem not_before (hij : i < j) : ¬ T.box j ≤ T.box i := by
  intro he
  rcases he.eq_or_lt with h | h
  · exact hij.ne (T.box_injective h.symm)
  · exact hij.not_gt (T.property j i h)

private theorem between {c : Cell} (hl : T.box i < c) (hr : c < T.box j) :
    ∃ k : Fin n, i < k ∧ k < j ∧ T.box k = c := by
  obtain ⟨k, hk, rfl⟩ := T.earlier j hr
  exact ⟨k, T.property i k hl, hk, rfl⟩

theorem close_ne (hij : i < j) (near : j.val ≤ i.val + 2) :
    T.content j ≠ T.content i := by
  intro he
  unfold content at he
  have hn := T.not_before hij
  rw [Prod.le_def] at hn
  have hr : (T.box i).1 < (T.box j).1 := by omega
  have hc : (T.box i).2 < (T.box j).2 := by omega
  obtain ⟨k, hik, hkj, hk⟩ := T.between (i := i) (j := j)
    (c := ((T.box i).1, (T.box j).2))
    (lt_of_le_not_ge (by simp [Prod.le_def, hc.le]) (by simp [Prod.le_def, hc.not_ge]))
    (lt_of_le_not_ge (by simp [Prod.le_def, hr.le]) (by simp [Prod.le_def, hr.not_ge]))
  obtain ⟨l, hil, hlj, hl⟩ := T.between (i := i) (j := j)
    (c := ((T.box j).1, (T.box i).2))
    (lt_of_le_not_ge (by simp [Prod.le_def, hr.le]) (by simp [Prod.le_def, hr.not_ge]))
    (lt_of_le_not_ge (by simp [Prod.le_def, hc.le]) (by simp [Prod.le_def, hc.not_ge]))
  have e : k = l := by omega
  rw [e, hl] at hk
  have hp := congrArg Prod.fst hk.symm
  exact hr.ne hp

theorem axial_unit (hij : i.val + 1 = j.val) (cmp : T.box i < T.box j) :
    T.content j - T.content i = 1 ∨ T.content j - T.content i = -1 := by
  have h := cmp.le
  rw [Prod.le_def] at h
  have ne := T.close_ne (i := i) (j := j) (by omega) (by omega)
  unfold content at ne ⊢
  by_contra! wrong
  by_cases hrow : (T.box i).1 < (T.box j).1
  · obtain ⟨k, hik, hkj, _⟩ := T.between (i := i) (j := j)
      (c := ((T.box i).1 + 1, (T.box i).2))
      (lt_of_le_not_ge (by simp [Prod.le_def]) (by simp [Prod.le_def]))
      (lt_of_le_not_ge (by simp only [Prod.le_def]; omega) (by simp only [Prod.le_def]; omega))
    omega
  · obtain ⟨k, hik, hkj, _⟩ := T.between (i := i) (j := j)
      (c := ((T.box i).1, (T.box i).2 + 1))
      (lt_of_le_not_ge (by simp [Prod.le_def]) (by simp [Prod.le_def]))
      (lt_of_le_not_ge (by simp only [Prod.le_def]; omega) (by simp only [Prod.le_def]; omega))
    omega

theorem gap_sq (hij : i.val + 1 = j.val) :
    1 ≤ (eigen μ T j - eigen μ T i)^2 := by
  have hn := T.close_ne (i := i) (j := j) (by omega) (by omega)
  have h : 1 ≤ T.content j - T.content i ∨ T.content j - T.content i ≤ -1 := by omega
  have h' : (1 : ℝ) ≤ eigen μ T j - eigen μ T i ∨ eigen μ T j - eigen μ T i ≤ -1 := by
    unfold eigen
    exact_mod_cast h
  rcases h' with h' | h' <;> nlinarith

end Fourier.Contents.Tableau
