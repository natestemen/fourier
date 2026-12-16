import Fourier.Triangular
import Fourier.OrthogonalForm

/-!
# The signed strip coefficients really are Young eigenvectors

Swapping adjacent positions reverses one oriented pair in the product
of square roots. Compare the products without division, including the
case of a blocked exchange. The same identity with negated contents
gives the horizontal vector.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Strip
open Equiv Triangular Word Contents

variable {h : ℕ} {i j : Fin h}

private def extra (a b : Fin h) (x : ℝ) (u v : Fin h) : ℝ :=
  if u = a then if v = b then x else 1 else 1

private theorem extra_prod (a b : Fin h) (x : ℝ) :
    (∏ u, ∏ v, extra a b x u v) = x := by
  rw [Fintype.prod_eq_single a]
  · simp [extra]
  · intro u hu
    simp [extra, hu]

private theorem order (hij : i.val + 1 = j.val) (u v : Fin h)
    (hne : ¬ (u = i ∧ v = j)) (hnr : ¬ (u = j ∧ v = i)) :
    swap i j u < swap i j v ↔ u < v := by
  simp only [swap_apply_def]
  split_ifs <;> simp only [Fin.lt_def] <;> omega

theorem swap_root (q : Fin h → ℝ) (hij : i.val + 1 = j.val) :
    root (q ∘ swap i j) * Real.sqrt (1 - (q j - q i)⁻¹) =
      root q * Real.sqrt (1 + (q j - q i)⁻¹) := by
  have lt : i < j := Fin.lt_def.mpr (by omega)
  have reindex : root q =
      ∏ u, ∏ v, Real.sqrt (factor q (swap i j u) (swap i j v)) := by
    unfold root
    rw [← Equiv.prod_comp (swap i j) (fun a => ∏ b, Real.sqrt (factor q a b))]
    apply Finset.prod_congr rfl
    intro a _
    exact (Equiv.prod_comp (swap i j) (fun b => Real.sqrt (factor q (swap i j a) b))).symm
  rw [reindex, ← extra_prod j i (Real.sqrt (1 - (q j - q i)⁻¹)),
    ← extra_prod i j (Real.sqrt (1 + (q j - q i)⁻¹))]
  unfold root
  rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro u _
  rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro v _
  by_cases first : u = i ∧ v = j
  · obtain ⟨rfl,rfl⟩ := first
    have sub : q u - q v = -(q v - q u) := by ring
    simp [factor, extra, lt, lt.ne, lt.not_gt]
    rw [sub, inv_neg, sub_neg_eq_add]
  by_cases last : u = j ∧ v = i
  · obtain ⟨rfl,rfl⟩ := last
    simp [factor, extra, lt, lt.ne.symm, lt.not_gt]
  have e (a b : Fin h) (x : ℝ) (ne : ¬ (u = a ∧ v = b)) : extra a b x u v = 1 := by
    simp [extra]
    tauto
  rw [e j i _ last, e i j _ first]
  simp only [factor, Function.comp_apply, order hij u v first last]

private theorem gap_bound {q : Fin h → ℝ} (sep : Separated q) (ne : i ≠ j) :
    0 ≤ 1 - (q j - q i)⁻¹ ∧ 0 ≤ 1 + (q j - q i)⁻¹ := by
  have h (a b : Fin h) (hne : a ≠ b) : (q b - q a)⁻¹ ≤ 1 := by
    rcases sep a b hne with hn | hp
    · exact (inv_lt_zero.mpr hn).le.trans zero_le_one
    · exact inv_le_one_of_one_le₀ hp
  refine ⟨sub_nonneg.mpr (h i j ne), ?_⟩
  have hh := h j i ne.symm
  rw [show q i - q j = -(q j - q i) by ring, inv_neg] at hh
  linarith

theorem mix_root {q : Fin h → ℝ} (sep : Separated q) (hij : i.val + 1 = j.val) :
    mix (q j - q i) * root (q ∘ swap i j) = (1 + (q j - q i)⁻¹) * root q := by
  obtain ⟨a,b⟩ := gap_bound (i := i) (j := j) sep (by omega)
  rw [mix, show 1 - (q j - q i)⁻¹ ^ 2 =
    (1 - (q j - q i)⁻¹) * (1 + (q j - q i)⁻¹) by ring, Real.sqrt_mul a]
  calc
    _ = Real.sqrt (1 + (q j - q i)⁻¹) *
          (root (q ∘ swap i j) * Real.sqrt (1 - (q j - q i)⁻¹)) := by ring
    _ = _ := by
      rw [swap_root q hij, ← mul_assoc, mul_comm _ (root q), mul_assoc,
        ← sq, Real.sq_sqrt b, mul_comm]

/-- The actual two-term Young formula, including illegal zero-weight orders. -/
theorem vertical {q : Fin h → ℝ} (sep : Separated q) (τ : Perm (Fin h))
    (hij : i.val + 1 = j.val) :
    (q (τ j) - q (τ i))⁻¹ * V q τ +
      mix (q (τ j) - q (τ i)) * V q (τ * swap i j) = -V q τ := by
  have ne : i ≠ j := by omega
  have hs : ((Perm.sign (τ * swap i j) : ℤ) : ℝ) = -((Perm.sign τ : ℤ) : ℝ) := by
    rw [Perm.sign_mul, Perm.sign_swap ne, mul_neg_one]
    simp
  have eq := mix_root (Separated.permute q sep τ) hij
  simp only [Function.comp_apply] at eq
  unfold V
  rw [hs]
  change _ + _ * (-_ * (root ((q ∘ τ) ∘ swap i j) / _)) = _
  linear_combination (norm := ring) -((Perm.sign τ : ℤ) : ℝ) /
    Real.sqrt (h.factorial : ℝ) * eq

def H (q : Fin h → ℝ) (τ : Perm (Fin h)) : ℝ :=
  root (q ∘ τ) / Real.sqrt (h.factorial : ℝ)

/-- In physical horizontal coordinates the contents are the negatives
of the transposed contents q. -/
theorem horizontal {q : Fin h → ℝ} (sep : Separated q) (τ : Perm (Fin h))
    (hij : i.val + 1 = j.val) :
    (-(q (τ j) - q (τ i)))⁻¹ * H q τ +
      mix (-(q (τ j) - q (τ i))) * H q (τ * swap i j) = H q τ := by
  have eq := mix_root (Separated.permute q sep τ) hij
  simp only [Function.comp_apply] at eq
  rw [mix_neg, inv_neg, H, H, ← mul_div_assoc, ← mul_div_assoc]
  change _ + mix _ * root ((q ∘ τ) ∘ swap i j) / _ = _
  rw [eq]
  ring

theorem H_sq {q : Fin h → ℝ} (sep : Separated q) (τ : Perm (Fin h)) :
    H q τ ^ 2 = V q τ ^ 2 := by
  rw [H, div_pow, root_sq_separated _ (sep.permute q τ), Real.sq_sqrt (by positivity),
    V_sq q sep]

theorem sum_H_sq {q : Fin h → ℝ} (sep : Separated q) : (∑ τ, H q τ ^ 2) = 1 := by
  simp_rw [H_sq sep, sum_V_sq q sep]

end Fourier.Strip
