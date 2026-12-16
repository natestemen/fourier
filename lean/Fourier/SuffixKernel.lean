import Fourier.SignedCut
import Fourier.SignedWeights

/-!
# Exact kernel of a block of singleton sweeps

Compute the suffix on arbitrary cut data. A fixed right tableau
selects a cut shape and a suffix path. The left tableau sums over
the same path and every old tableau. This identity follows from the
two Fourier transforms and the live matching factorization.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut
open Contents Prefix PieriDetour

variable {n k : ℕ} {μ : Shape n} {ν : Shape (n+k)}

def scale (μ : Shape n) : ℝ :=
  Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial)

theorem scale_pos (μ : Shape n) : 0 < scale μ := by
  have := tableau_card_pos μ
  unfold scale
  positivity

private theorem dim (A : Shape n) : PieriDetour.dimension A.val = Fintype.card (Tableau A) := by
  rcases A with ⟨D,hD⟩
  subst n
  rfl

theorem scale_ratio (μ : Shape n) (ν : Shape (n+k)) :
    scale ν / scale μ * Real.sqrt (k.factorial : ℝ) = normalization μ.val ν.val := by
  have hm : (Fintype.card (Tableau μ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (tableau_card_pos μ).ne'
  have hf : (↑((n+k).choose n) : ℝ) * n.factorial * k.factorial = (↑(n+k).factorial : ℝ) := by
    exact_mod_cast (show (n+k).choose n * n.factorial * k.factorial = (n+k).factorial by
      simpa using Nat.choose_mul_factorial_mul_factorial (Nat.le_add_right n k))
  have hp := Nat.choose_pos (Nat.le_add_right n k)
  rw [normalization, dim μ, dim ν, μ.property, ν.property, scale, scale,
    ← Real.sqrt_div (by positivity), ← Real.sqrt_mul (by positivity)]
  congr 1
  rw [← hf]
  field_simp

theorem rep_pack (a : Mask n k) (p : GroupN n) (r : Path μ k ν) (Y : Tableau ν) (Q : Tableau μ) :
    (representation _).rep ν (pack n k (a,p)) Y (r.attach Q) =
      ∑ P : Tableau μ, (representation _).rep ν (base a) Y (r.attach P) *
        (representation _).rep μ p P Q := by
  rw [pack_mul, (representation _).mul, Matrix.mul_apply]
  symm
  refine Fintype.sum_of_injective r.attach (fun _ _ he => (r.attach_eq r _ _ he).2) _ _ ?_ ?_
  · intro X hx
    obtain ⟨⟨κ,t,V⟩,rfl⟩ := (basis n k ν).surjective X
    rw [basis_apply]
    by_cases he : κ = μ
    · subst κ
      have ne : t ≠ r := by rintro rfl; exact hx ⟨V,rfl⟩
      rw [other_path t r ne, mul_zero]
    · rw [other_shape t r he, mul_zero]
  · intro P
    rw [same]

theorem suffix_kernel (x : Space n k) (r : Path μ k ν) (Y : Tableau ν) (Q : Tableau μ) :
    suffix n k x ⟨ν,Y,r.attach Q⟩ =
      ∑ a : Mask n k, ∑ P : Tableau μ,
        ((scale ν / scale μ * (representation _).rep ν (base a) Y (r.attach P) : ℝ) : ℂ) *
          x a ⟨μ,P,Q⟩ := by
  obtain ⟨f,rfl⟩ := (front n k).surjective x
  rw [factorization, fourier_apply, ← Equiv.sum_comp (pack n k), Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [rep_pack a _ r, front_apply, fourier_apply, Finset.mul_sum, Complex.ofReal_sum,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun P _ => Finset.sum_congr rfl fun p _ => ?_
  have he : scale ν * ((representation _).rep ν (base a) Y (r.attach P) *
      (representation _).rep μ p P Q) =
      scale ν / scale μ * (representation _).rep ν (base a) Y (r.attach P) *
      (scale μ * (representation _).rep μ p P Q) := by
    have nz := (scale_pos μ).ne'
    field_simp
  rw [show (Real.sqrt ((Fintype.card (Tableau ν) : ℝ) / (n+k).factorial)) = scale ν from rfl,
    he, Complex.ofReal_mul]
  simp only [Complex.ofReal_mul,scale,mul_assoc]

end Fourier.Young.Cut
