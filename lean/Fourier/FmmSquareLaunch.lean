import Mathlib.Data.Matrix.ColumnRowPartitioned
import Fourier.FmmSquareFilters
import Fourier.FmmWalk

/-!
# Raw source launches for the square reduction

A launch first splits a clean label between the live space and its own
failure space. Only the right launch applies the enlarged star transform,
and only to the live space. All unused binary labels are reflected as
part of their own source, including those with zero live amplitude.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square
open FiniteExterior Real Finset

abbrev Room (I U V : Type) := Option I ⊕ (I ⊕ U) ⊕ (I ⊕ V)

section
variable {I : Type} [Fintype I] [DecidableEq I] (U V : Type)
    [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V]

def accept (f : I → ℝ) : Matrix (Option I) (I ⊕ U) ℂ :=
  Matrix.of fun w => Sum.elim (fun i => if w = some i then (f i:ℂ) else 0) (fun _ => 0)

def reject (f : I → ℝ) : Matrix (I ⊕ U) (I ⊕ U) ℂ :=
  Matrix.diagonal (Sum.elim (fun i => ((√(1-f i^2):ℝ):ℂ)) (fun _ => 1))

omit [Fintype U] [DecidableEq U] in
theorem live_apply (M : Matrix (Option I) (Option I) ℂ) (f : I → ℝ)
    (w : Option I) (i : I) :
    (M * accept U f) w (.inl i) = M w (some i) * f i := by
  simp [Matrix.mul_apply,accept]

omit [Fintype U] [DecidableEq U] in
theorem dead_apply (M : Matrix (Option I) (Option I) ℂ) (f : I → ℝ)
    (w : Option I) (i : U) :
    (M * accept U f) w (.inr i) = 0 := by
  simp [Matrix.mul_apply,accept]

omit [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V] in
theorem weight (M : Matrix (Option I) (Option I) ℂ) (f g : I → ℝ)
    (i j : I) :
    ((accept U f)ᴴ * (M * accept V g)) (.inl i) (.inl j) =
      (f i:ℂ) * (M (some i) (some j) * g j) := by
  rw [Matrix.mul_apply]
  simp only [live_apply]
  simp [accept,apply_ite (starRingEnd ℂ)]

theorem split_iso (f : I → ℝ) (hf : ∀ i, f i ^ 2 ≤ 1) :
    (accept U f)ᴴ * accept U f + (reject U f)ᴴ * reject U f = 1 := by
  ext i j
  by_cases h : i = j
  · subst j
    cases i with
    | inl i =>
      simp [Matrix.mul_apply,accept,reject,← sq]
      rw [← Complex.ofReal_pow,← Complex.ofReal_pow,Real.sq_sqrt (sub_nonneg.mpr (hf i))]
      simp
    | inr u => simp [Matrix.mul_apply,accept,reject]
  · cases i <;> cases j <;> simp_all [Matrix.mul_apply,accept,reject]
    exact Or.inl fun e => (h e.symm).elim
end

variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)
    (spare : Fintype.card I < p.K) (r : ℕ) (U V : Type)
    [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V]

def L : Matrix (Room I U V) (I ⊕ U) ℂ :=
  Matrix.fromRows (accept U S.post) (Matrix.fromRows (reject U S.post) 0)

def prep : Matrix (Room I U V) (I ⊕ V) ℂ :=
  Matrix.fromRows (accept V S.pre) (Matrix.fromRows 0 (reject V S.pre))

def liveStar : Matrix (Room I U V) (Room I U V) ℂ :=
  Matrix.fromBlocks (S.enlarge spare r).geom.matrix 0 0 1

def R : Matrix (Room I U V) (I ⊕ V) ℂ :=
  S.liveStar spare r U V * S.prep U V

omit [DecidableEq V] in
theorem L_iso : (S.L U V)ᴴ * S.L U V = 1 := by
  simp only [L,Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose,
    Matrix.fromCols_mul_fromRows,Matrix.mul_zero,add_zero]
  exact split_iso U _ S.post_sq

omit [DecidableEq U] in
theorem prep_iso : (S.prep U V)ᴴ * S.prep U V = 1 := by
  simp only [prep,Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose,
    Matrix.fromCols_mul_fromRows,Matrix.mul_zero,zero_add]
  exact split_iso V _ S.pre_sq

theorem liveStar_iso : (S.liveStar spare r U V)ᴴ * S.liveStar spare r U V = 1 := by
  rw [liveStar,Matrix.fromBlocks_conjTranspose,Matrix.fromBlocks_multiply]
  simp [(S.enlarge spare r).orthogonal.1,Matrix.fromBlocks_one]

theorem R_iso : (S.R spare r U V)ᴴ * S.R spare r U V = 1 := by
  rw [R,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc _ _ (S.prep U V),
    S.liveStar_iso,Matrix.one_mul,S.prep_iso]

theorem cross : (S.L U V)ᴴ * S.R spare r U V =
    (sin (π / 6) : ℂ) • Matrix.fromBlocks S.geom.matrix 0 0 0 := by
  simp only [L,R,liveStar,prep,Matrix.fromBlocks_mul_fromRows,
    Matrix.conjTranspose_fromRows_eq_fromCols_conjTranspose,Matrix.fromCols_mul_fromRows,
    Matrix.mul_zero,Matrix.one_mul,Matrix.zero_mul,Matrix.conjTranspose_zero,
    zero_add,add_zero,Real.sin_pi_div_six]
  ext i j
  cases i <;> cases j
  · rw [weight,Matrix.smul_apply,Matrix.fromBlocks_apply₁₁,smul_eq_mul]
    simp only [Geometry.matrix,Matrix.of_apply,← Complex.ofReal_mul,S.filtered]
  · rw [Matrix.mul_apply]; simp [dead_apply]
  all_goals rw [Matrix.mul_apply]; simp [accept]

end Fourier.Fmm.Square
