import Fourier.DyadicRotation
import Fourier.CliffordExecution

/-!
# Computed rotations as priced hybrid slots

The ideal operation uses the full-space extension in `ComputedRotation`.
The physical slot is the literal indexed Clifford+T word. In particular
the proof of linearity and the implementation witness require no
additional circuit assumption, in either direction.
-/

noncomputable section
namespace Fourier.CliffordT.Rotation
open Boolean Hybrid

variable {m n k r : ℕ}

theorem inverse_error (U W : Unitary m) {δ : ℝ} (h : ‖op U - op W‖ ≤ δ) :
    ‖op U.symm - op W.symm‖ ≤ δ := by
  apply ContinuousLinearMap.opNorm_le_bound _ ((norm_nonneg _).trans h)
  intro x
  have bound : ‖U (W.symm x) - W (W.symm x)‖ ≤ δ * ‖W.symm x‖ :=
    ContinuousLinearMap.le_of_opNorm_le _ h (W.symm x)
  rw [LinearIsometryEquiv.apply_symm_apply,LinearIsometryEquiv.norm_map,
    ← dist_eq_norm_sub,dist_comm] at bound
  change ‖U.symm x - W.symm x‖ ≤ _
  rw [← dist_eq_norm_sub,← U.isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply]
  exact bound

variable (p : Program n k) (o : Fin r → Fin (n+k)) (V : Fin r → Circuit 1)

theorem pair_reverse (w : Bits (n+k)) (ψ : State (n+k+1)) :
    pair w (eval (reverse (circuit p o V)) ψ) =
      (action V (opened p w ∘ o)).symm (pair w ψ) := by
  apply (action V (opened p w ∘ o)).injective
  rw [LinearIsometryEquiv.apply_symm_apply,← pair_circuit,eval_reverse,
    LinearIsometryEquiv.apply_symm_apply]

theorem reverse_cleanup (ψ : State (n+k+1)) (h : Clean n k ψ) :
    Clean n k (eval (reverse (circuit p o V)) ψ) := by
  intro w hw
  rw [pair_reverse,h w hw,map_zero]

/-- Package a literal word and its target, charging the actual operator
error as the hybrid tolerance. -/
def slot (gs : Circuit m) (U : Unitary m) : Step (State m) where
  promise _ := True
  ideal := U
  physical := (eval gs).toIsometryEquiv
  physical_zero := map_zero (eval gs)
  ideal_norm x _ := U.norm_map x
  tolerance := ‖op (eval gs) - op U‖
  nonneg := norm_nonneg _
  accuracy x _ := by
    rw [dist_eq_norm_sub]
    exact ContinuousLinearMap.le_opNorm (op (eval gs) - op U) x

theorem slot_linear (gs : Circuit m) (U : Unitary m) : LinearOnPromise (slot gs U) :=
  ⟨⊤,U.toLinearEquiv.toLinearMap,fun _ => iff_of_true trivial Submodule.mem_top,fun _ _ => rfl⟩

theorem slot_implements (gs : Circuit m) (U : Unitary m) {P : ℕ} (h : gs.length ≤ P) :
    Implements (fun _ => P) (slot gs U) gs :=
  ⟨h,fun _ => rfl⟩

/-- A single pair of certified words and angles establishes both
directions of the entire computed rotation as priced slots. -/
theorem slots {a η : Fin r → ℝ} {price : Fin r → ℕ}
    (ok : ∀ i, Certified (V i) (a i) (η i) (price i))
    (θ : Bits n → ℝ) {δ : ℝ} (hδ : 0 ≤ δ)
    (arith : ∀ x, |decode a (p.answer o x) - θ x| ≤ δ) :
    let gs := circuit p o V
    let U := ideal p o a θ
    let P := 30*k + ∑ i, (2*price i+2)
    let err := 2*(∑ i, η i)+δ
    Implements (fun _ => P) (slot gs U) gs ∧ (slot gs U).tolerance ≤ err ∧
    Implements (fun _ => P) (slot (reverse gs) U.symm) (reverse gs) ∧
    (slot (reverse gs) U.symm).tolerance ≤ err := by
  obtain ⟨len,_,err⟩ := guarantee p o V ok θ hδ arith
  refine ⟨slot_implements _ _ len,err,slot_implements _ _ (by rw [reverse_length]; exact len),?_⟩
  change ‖op (eval (reverse (circuit p o V))) - op (ideal p o a θ).symm‖ ≤ _
  rw [eval_reverse]
  exact inverse_error _ _ err

end Fourier.CliffordT.Rotation
