import Fourier.FmmOperands
import Fourier.DigitSequence

/-!
# Operator error of a computed probability gate with perturbed data

Control-dependent errors are measured on the two real amplitudes, so
the estimate remains uniform when a child mass approaches zero. The
result is a certificate for a literal word and its clean inverse.
-/

namespace Fourier.Fmm.Gate
open FiniteExterior Real CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Rotation CliffordT.Synthesis

noncomputable section
variable (a : Plan)

def Close (α β : ℝ) := (cos α-cos β)^2 + (sin α-sin β)^2 ≤ (4*a.u)^2

theorem rotate_close {α β : ℝ} (h : Close a α β) (x : Qubit) :
    dist (rot α x) (rot β x) ≤ 6*a.u * ‖x‖ := by
  have hu : 0 ≤ a.u := tol_nonneg _
  have h1 : |cos α-cos β| + |sin α-sin β| ≤ 6*a.u := by
    apply le_of_sq_le_sq _ (by positivity)
    unfold Close at h
    nlinarith [sq_nonneg (|cos α-cos β|-|sin α-sin β|),sq_abs (cos α-cos β),sq_abs (sin α-sin β)]
  have e : rot α x - rot β x = ((cos α - cos β : ℝ) : ℂ) • x +
        ((sin α - sin β : ℝ) : ℂ) • J x := by
    simp only [rot_apply,turn,Complex.ofReal_sub]
    module
  rw [dist_eq_norm_sub,e]
  apply (norm_add_le _ _).trans
  rw [norm_smul,norm_smul,LinearIsometryEquiv.norm_map,Complex.norm_real,Complex.norm_real,
    Real.norm_eq_abs,Real.norm_eq_abs,←add_mul]
  exact mul_le_mul_of_nonneg_right h1 (norm_nonneg _)

variable {n k j b : ℕ}

theorem refined_error (P : Program n k) (o : Fin b → Fin (n+k)) (w : Fin b → ℝ)
    (α β : Bits n → ℝ) (h : ∀ x, Close a (α x) (β x)) :
    ‖op (ideal P o w α) - op (ideal P o w β)‖ ≤ 6*a.u := by
  have hu : 0 ≤ a.u := tol_nonneg _
  apply block_error _ _ (by positivity)
  intro v ψ
  rw [ideal,ideal,pair_direct,pair_direct]
  split
  · exact rotate_close _ (h _) _
  · rw [dist_self]; positivity

def allowance := ((a.b:ℝ)+1)*a.δ + 3*a.u/2 + 6*a.u

def reference (P : Program n k) (en : Fin (n+k)) (A B : Word (2*j) (n+k)) (θ : Bits n → ℝ) :
    Unitary (n+tapeSize k j a.b+1) :=
  let t := tape P en A B a.b
  ideal t.program t.digits (weights a.b) θ

private theorem refine_block {gs : Circuit (n+k+1)} {δ : ℝ} {P : ℕ}
    (q : Program n k) (o : Fin b → Fin (n+k)) (w : Fin b → ℝ)
    (α θ : Bits n → ℝ) (skip : Bits n → Prop)
    (ok : Probability.Guarantee (m := k) gs (ideal q o w α) α skip δ P)
    (h : ∀ x, Close a (α x) (θ x)) :
    Digit.Block n k gs (ideal q o w θ) (δ+6*a.u) P := by
  refine ⟨ok.price,?_,fun ψ hψ => (ok.clean ψ hψ).1,fun ψ hψ => (ok.clean ψ hψ).2,
    Digit.ideal_clean q o w θ⟩
  exact (norm_sub_le_norm_sub_add_norm_sub _ (op (ideal q o w α)) _).trans
    (add_le_add ok.err (refined_error a q o w α θ h))

theorem compiled (K : Routine) (P : Program n k) (en : Fin (n+k)) (A B : Word (2*j) (n+k))
    (θ : Bits n → ℝ) (h : ∀ x, Close a (physical P en A B x) (θ x)) :
    Digit.Block n (tapeSize k j a.b) (Probability.compile K P en A B a.b a.s)
      (reference a P en A B θ) (allowance a)
      (30*(k + 2100*(j+a.b+1)^2) + (a.b+1)*(2*K.price a.s+2)) := by
  let t := tape P en A B a.b
  exact refine_block a t.program t.digits (weights a.b) (physical P en A B) θ
    (Probability.skip P en A B) (Probability.complete K P en A B a.b a.s) h

theorem reference_pair (P : Program n k) (en : Fin (n+k)) (A B : Word (2*j) (n+k))
    (θ : Bits n → ℝ) (x : Bits n) (ψ : State (n+tapeSize k j a.b+1)) :
    pair (fresh (tapeSize k j a.b) x) (reference a P en A B θ ψ) =
      rot (θ x) (pair (fresh (tapeSize k j a.b) x) ψ) := ideal_clean _ _ _ _ _ _

end
end Fourier.Fmm.Gate
