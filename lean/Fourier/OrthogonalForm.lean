import Fourier.Axial
import Fourier.WordAction

/-!
# Young's orthogonal form on standard tableaux

The matrix convention is row S, column T. The off-diagonal entry is
the nonnegative square root. Restricting the operators on words makes
the Coxeter relations insensitive to missing tableau orders.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young
open Contents Equiv Word

variable {n : ℕ} (μ : Shape n)

theorem eigen_injective : Function.Injective (eigen μ) := by
  intro S T he
  have h : (⟨μ,S⟩ : Sigma (Tableau (n := n))) = ⟨μ,T⟩ := separates n he
  exact eq_of_heq (Sigma.ext_iff.mp h).2

def generator (i j : Fin n) : Matrix (Tableau μ) (Tableau μ) ℝ :=
  Matrix.of fun S T =>
    (if S = T then (gap i j (eigen μ S))⁻¹ else 0) +
    (if eigen μ T = flip i j (eigen μ S) then mix (gap i j (eigen μ S)) else 0)

variable {μ} {i j : Fin n}

theorem blocked (hij : i.val + 1 = j.val) (S : Tableau μ) (cmp : S.box i < S.box j) :
    mix (gap i j (eigen μ S)) = 0 := by
  apply mix_unit
  unfold gap eigen
  exact_mod_cast S.axial_unit hij cmp

theorem exchange_word (S : Tableau μ) (hij : i.val + 1 = j.val)
    (hc : ¬ S.box i < S.box j) :
    eigen μ (S.exchange i j hij hc) = flip i j (eigen μ S) := rfl

theorem generator_axial (hij : i.val + 1 = j.val) (T : Tableau μ) :
    generator μ i j T T * (eigen μ T j - eigen μ T i) = 1 := by
  have hn : eigen μ T j ≠ eigen μ T i :=
    fun h => T.close_ne (i := i) (j := j) (by omega) (by omega) (Int.cast_injective (α := ℝ) h)
  have hne : eigen μ T ≠ flip i j (eigen μ T) := by
    intro h
    exact hn (by simpa [Word.flip] using congrFun h j)
  simp only [generator, Matrix.of_apply, if_neg hne, add_zero, gap]
  exact inv_mul_cancel₀ (sub_ne_zero.mpr hn)

theorem generator_support (hij : i.val + 1 = j.val) (S T : Tableau μ) (hne : S ≠ T)
    (h : generator μ i j S T ≠ 0) (k : Fin n) : S.box k = T.box (swap i j k) := by
  simp only [generator, Matrix.of_apply, if_neg hne, zero_add] at h
  split at h
  next e =>
    have hc : ¬ S.box i < S.box j := fun hc => h (blocked hij S hc)
    have ht := eigen_injective μ (e.trans (exchange_word S hij hc).symm)
    rw [ht, Tableau.exchange_box, swap_apply_self]
  next => contradiction

theorem symmetric (μ : Shape n) (i j : Fin n) :
    (generator μ i j)ᵀ = generator μ i j := by
  ext S T
  by_cases he : S = T
  · subst T
    rfl
  simp only [Matrix.transpose_apply, generator, Matrix.of_apply, if_neg he, if_neg (Ne.symm he),
    zero_add]
  have rev : eigen μ S = flip i j (eigen μ T) ↔ eigen μ T = flip i j (eigen μ S) := by
    constructor <;> intro h <;> rw [h, flip_twice]
  by_cases ht : eigen μ T = Word.flip i j (eigen μ S)
  · rw [if_pos ht, if_pos (rev.mpr ht), ht, gap_flip, mix_neg]
  · rw [if_neg ht, if_neg (mt rev.mp ht)]

def restrict (μ : Shape n) (f : W n → ℝ) : Tableau μ → ℝ := f ∘ eigen μ

theorem action (μ : Shape n) (hij : i.val + 1 = j.val) (f : W n → ℝ) :
    generator μ i j *ᵥ restrict μ f = restrict μ (step i j f) := by
  funext S
  simp only [Matrix.mulVec, dotProduct, generator, Matrix.of_apply, add_mul, ite_mul,
    zero_mul, Finset.sum_add_distrib, restrict, Function.comp_apply, step]
  rw [Finset.sum_ite_eq (Finset.univ : Finset (Tableau μ)) S, if_pos (Finset.mem_univ S)]
  congr 1
  by_cases hc : S.box i < S.box j
  · simp [blocked hij S hc]
  · have eq := exchange_word S hij hc
    simp_rw [← eq, (eigen_injective μ).eq_iff]
    simp

private theorem check_words (μ : Shape n) {M N : Matrix (Tableau μ) (Tableau μ) ℝ}
    (h : ∀ f : W n → ℝ, M *ᵥ restrict μ f = N *ᵥ restrict μ f) : M = N := by
  apply Matrix.ext_iff_mulVec.mpr
  intro v
  have e : restrict μ (Function.extend (eigen μ) v 0) = v :=
    funext fun a => (eigen_injective μ).extend_apply v 0 a
  exact e ▸ h (Function.extend (eigen μ) v 0)

theorem generator_sq (μ : Shape n) (i j : Fin n) (hij : i.val + 1 = j.val) :
    generator μ i j * generator μ i j = 1 := by
  apply check_words μ
  intro f
  rw [← Matrix.mulVec_mulVec, action μ hij, action μ hij, Matrix.one_mulVec]
  exact funext fun S => twice i j f (eigen μ S) (S.gap_sq hij)

theorem generator_far (μ : Shape n) (i j k l : Fin n)
    (hij : i.val + 1 = j.val) (hkl : k.val + 1 = l.val) (hjk : j < k) :
    generator μ i j * generator μ k l = generator μ k l * generator μ i j := by
  apply check_words μ
  intro f
  simp only [← Matrix.mulVec_mulVec, action μ hij, action μ hkl]
  exact funext fun S => Word.disjoint i j k l (by omega) hjk (by omega) f (eigen μ S)

theorem generator_braid (μ : Shape n) (i j k : Fin n)
    (hij : i.val + 1 = j.val) (hjk : j.val + 1 = k.val) :
    generator μ i j * generator μ j k * generator μ i j =
      generator μ j k * generator μ i j * generator μ j k := by
  apply check_words μ
  intro f
  simp only [← Matrix.mulVec_mulVec, action μ hij, action μ hjk]
  funext S
  apply braid i j k (by omega) (by omega) f (eigen μ S) (S.gap_sq hij) (S.gap_sq hjk)
  exact sub_ne_zero.mpr (fun h =>
    S.close_ne (i := i) (j := k) (by omega) (by omega) (Int.cast_injective (α := ℝ) h))

end Fourier.Young
