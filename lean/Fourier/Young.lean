import Fourier.Connectivity
import Fourier.Murphy
import Fourier.ShapeCount
import Fourier.Transform

/-!
# Orthogonality and the two-index Young Fourier matrix

Use orthogonality of each adjacent matrix to force a nonzero entry along
every standard exchange. This completes the connectivity part of Schur's
criterion. The remaining inputs are an orthogonal representation with the
specified local entries and, for inversion, the dimension identity.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young
open Contents Equiv

variable {n : ℕ} {ρ : YoungFamily n} (h : Generators ρ)

include h in
theorem exchange_ne_zero {μ : Shape n} {S T : Tableau μ} {i j : Fin n}
    (hij : i.val + 1 = j.val) (edge : ∀ k, S.box k = T.box (swap i j k)) :
    ρ.rep μ (swap i j) S T ≠ 0 := by
  intro hz
  have col := Schur.columns ρ μ (swap i j) T T
  rw [if_pos rfl, Finset.sum_eq_single_of_mem T (Finset.mem_univ _) _] at col
  · have ax := congrArg (fun x : ℝ => x ^ 2) (h.axial μ i j hij T)
    dsimp only at ax
    rw [mul_pow, sq (ρ.rep μ (swap i j) T T), col, one_mul, one_pow] at ax
    exact Tableau.swap_gap hij edge ax
  · intro R _ hr
    by_cases hn : ρ.rep μ (swap i j) R T = 0
    · rw [hn, zero_mul]
    have hs : R = S := Tableau.ext fun k =>
      (h.support μ i j hij R T hr hn k).trans (edge k).symm
    rw [hs, hz, zero_mul]

/-- Jucys–Murphy elements are common group-algebra observables on all shapes. -/
def spectrum : Schur.Spectrum ρ (Fin n) where
  weights := weights
  eigen := eigen
  diag := fun μ i => (weighted ρ μ i).trans (diagonal h μ i)
  separates := separates n
  connected := by
    intro μ
    apply Tableau.support_connected
    rintro S T ⟨i, j, hij, edge⟩
    have rev (k) : S.box k = T.box (swap i j k) := by
      rw [edge, swap_apply_self]
    exact ⟨swap i j, exchange_ne_zero h hij rev⟩

abbrev Label (n : ℕ) := Transform.Label (Tableau (n := n))

/-- Full complex Fourier equivalence conditional on the Young construction
and the dimension count. Both tableau indices are retained. -/
def qft (h : Generators ρ)
    (dim : (∑ μ : Shape n, Fintype.card (Tableau μ) ^ 2) = n.factorial) :
    (GroupN n → ℂ) ≃ₗ[ℂ] (Label n → ℂ) :=
  Transform.symmetric ρ (spectrum h) dim

theorem qft_apply (h : Generators ρ)
    (dim : (∑ μ : Shape n, Fintype.card (Tableau μ) ^ 2) = n.factorial)
    (x : GroupN n → ℂ) (μ : Shape n) (P Q : Tableau μ) :
    qft h dim x ⟨μ,P,Q⟩ = ∑ g : GroupN n,
      ((Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) *
        ρ.rep μ g P Q : ℝ) : ℂ) * x g := by
  have he : Fintype.card (GroupN n) = n.factorial := by simp [GroupN, Fintype.card_perm]
  rw [← he]
  rfl

end Fourier.Young
