import Fourier.ComputedRotation
import Fourier.BooleanCompare

/-!
# Dyadic angles and exact shortcuts

The integer j stored in b+1 little-endian wires represents Ry(jπ/2^b).
One library half word suffices per bit. At the high bit this is exactly
the two-gate word Z followed by H. Negative increments can use the
literal inverse of a certified word, with its price and error unchanged.
-/

noncomputable section
namespace Fourier.CliffordT.Rotation
open Boolean

theorem Certified.inverse {V : Circuit 1} {a η : ℝ} {P : ℕ}
    (h : Certified V a η P) : Certified (reverse V) (-a) η P := by
  refine ⟨by simpa using h.cost, h.nonneg, ?_⟩
  obtain ⟨z,hz,err⟩ := h.approx
  have nz : z ≠ 0 := norm_ne_zero_iff.mp (by rw [hz]; norm_num)
  refine ⟨z⁻¹,by rw [norm_inv,hz,inv_one],?_⟩
  apply ContinuousLinearMap.opNorm_le_bound _ h.nonneg
  intro x
  let y := z⁻¹ • rot (-a/2) x
  have hy : ‖y‖ = ‖x‖ := by
    rw [show y = z⁻¹ • rot (-a/2) x from rfl,norm_smul,norm_inv,hz,inv_one,one_mul,
      LinearIsometryEquiv.norm_map]
  have he : z • rot (a / 2) y = x := by
    unfold y
    rw [map_smul,rot_add,show a/2 + -a/2 = 0 by ring,rot_zero,smul_smul,
      mul_inv_cancel₀ nz,one_smul]
  have bound : dist (eval V y) (z • rot (a/2) y) ≤ η * ‖y‖ := by
    rw [dist_eq_norm_sub]
    exact ContinuousLinearMap.le_of_opNorm_le _ err y
  rw [he,hy,dist_comm] at bound
  change ‖eval (reverse V) x - y‖ ≤ _
  rw [← dist_eq_norm_sub,eval_reverse,← (eval V).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply]
  exact bound

theorem exact_zero : Certified [] 0 0 0 := by
  have eq : op (eval []) = op (rot (0 / 2)) := by
    ext x b
    change eval [] x b = rot (0 / 2) x b
    rw [zero_div,rot_zero,eval_nil]
  exact ⟨le_rfl,le_rfl,1,norm_one,by rw [one_smul,eq,sub_self,norm_zero]⟩

/-- The half word for an enabled Ry(π) is H Z in matrix order. -/
theorem exact_pi : Certified [.phase 0 .z,.h 0] (Real.pi/2) 0 2 := by
  have eq : op (eval [.phase 0 .z,.h 0]) = op (rot (Real.pi/2/2)) := by
    ext x b
    change eval [.phase 0 .z,.h 0] x b = rot (Real.pi/2/2) x b
    rw [show Real.pi/2/2 = Real.pi/4 by ring,rot_row,Real.cos_pi_div_four,Real.sin_pi_div_four,
      eval_cons,eval_cons,eval_nil,Gate.h_apply,Gate.phase_apply,Gate.phase_apply]
    cases hb : b 0 <;> simp [hb,Phase.value,halfRoot]
  exact ⟨le_rfl,le_rfl,1,norm_one,by rw [one_smul,eq,sub_self,norm_zero]⟩

/-- Increments are half angles, consistent with the rotation convention. -/
def weights (b : ℕ) (i : Fin (b+1)) : ℝ := 2^i.val * (Real.pi / 2^(b+1))

@[simp] theorem top_weight (b : ℕ) : weights b (Fin.last b) = Real.pi / 2 := by
  rw [weights,Fin.val_last,pow_succ]
  field_simp

theorem top_certified (b : ℕ) :
    Certified [.phase 0 .z,.h 0] (weights b (Fin.last b)) 0 2 := by
  rw [top_weight]
  exact exact_pi

private theorem decode_powers {r : ℕ} (d : ℝ) (v : Bits r) :
    decode (fun i => 2^i.val * d) v = (Compare.value v : ℝ)*d := by
  unfold decode
  induction r with
  | zero => simp [Compare.value]
  | succ r ih =>
    rw [Fin.sum_univ_castSucc,Compare.value]
    have h := ih (fun i => v i.castSucc)
    simp only [Fin.val_castSucc,Fin.val_last]
    rw [h]
    cases v (Fin.last r) <;> simp [add_mul]

theorem decode_dyadic {b : ℕ} (v : Bits (b+1)) :
    decode (weights b) v = (Compare.value v : ℝ) * (Real.pi / 2^(b+1)) :=
  decode_powers _ v

/-- Put half the requested error into the encoded angle and divide the
remaining half evenly among the two uses of each library word. -/
theorem dyadic {n k b P : ℕ} (p : Program n k) (o : Fin (b+1) → Fin (n+k))
    (V : Fin (b+1) → Circuit 1) (θ : Bits n → ℝ) {δ : ℝ}
    (bits : 3 / 2^b ≤ δ)
    (arith : ∀ x, |(Compare.value (p.answer o x) : ℝ) * (Real.pi / 2^(b+1)) - θ x| ≤
      3 / (2 * 2^b))
    (ok : ∀ i, Certified (V i) (weights b i) (δ / (4 * ((b:ℝ)+1))) P) :
    (circuit p o V).length ≤ 30*k + (b+1)*(2*P+2) ∧
    (∀ ψ, Clean n k ψ → Clean n k (eval (circuit p o V) ψ)) ∧
    ‖op (eval (circuit p o V)) - op (ideal p o (weights b) θ)‖ ≤ δ := by
  have code : ∀ x, |decode (weights b) (p.answer o x) - θ x| ≤ 3 / (2 * 2^b) := by
    intro x
    rw [decode_dyadic]
    exact arith x
  obtain ⟨gates,clean,err⟩ := guarantee p o V ok θ (by positivity) code
  refine ⟨by simpa using gates,clean,err.trans ?_⟩
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
    Nat.cast_add,Nat.cast_one]
  have total : 2 * (((b : ℝ)+1) * (δ / (4 * ((b:ℝ)+1)))) = δ/2 := by
    field_simp
    ring
  rw [total,show (3:ℝ) / (2 * 2^b) = (3/2^b)/2 by ring]
  linarith

end Fourier.CliffordT.Rotation
