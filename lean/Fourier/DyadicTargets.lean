import Fourier.SolovayKitaev
import Fourier.DyadicRotation

/-!
# Integer generation of the dyadic one-qubit targets

There is no real-number oracle in the input to the synthesis routine.
Starting from cos(π/2) = 0, repeatedly halve the angle using integer
square roots. At a fixed scale 2R, the cosine underestimates by at most
one additional integer unit per step. Only the final sine needs to be
evaluated, so its square-root loss is paid once. The chosen denominator
has exactly j + 2p + 2 binary digits for depth j and precision p.
-/

namespace Fourier.CliffordT.Synthesis.Target
open Rotation

def cosine (R : ℕ) : ℕ → ℕ
  | 0 => 0
  | j+1 => Nat.sqrt (R * (2*R + cosine R j))

def sine (R j : ℕ) := Nat.sqrt (R * (2*R - cosine R j))

def scale (j p : ℕ) := 2^j * (2^p)^2

def input (j p : ℕ) : ℚ × ℚ :=
  let R := scale j p
  ((cosine R (j+1) : ℚ) / (2*R), (sine R j : ℚ) / (2*R))

theorem scale_eq (j p : ℕ) : 2 * scale j p = 2^(j + 2*p + 1) := by
  rw [scale,pow_succ' 2 (j+2*p),pow_add 2 j _,mul_comm 2 p,pow_mul]

noncomputable section

def angle (j : ℕ) : ℝ := Real.pi / 2^(j+1)

theorem twice (j : ℕ) : 2 * angle (j+1) = angle j := by
  rw [angle,angle,pow_succ _ (j+1)]
  ring

theorem range (j : ℕ) : 0 ≤ angle j ∧ angle j ≤ Real.pi/2 := by
  rw [angle]
  refine ⟨by positivity,div_le_div_of_nonneg_left Real.pi_pos.le (by norm_num) ?_⟩
  exact le_self_pow₀ (by norm_num) (by omega)

theorem cos_pos (j : ℕ) : 0 ≤ Real.cos (angle j) := by
  have h := range j
  exact Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos],h.2⟩

theorem sin_pos (j : ℕ) : 0 ≤ Real.sin (angle j) :=
  Real.sin_nonneg_of_nonneg_of_le_pi (range j).1 (by linarith [(range j).2,Real.pi_pos])

private theorem root (a : ℕ) :
    (a.sqrt : ℝ)^2 ≤ (a : ℝ) ∧ (a : ℝ) < ((a.sqrt : ℝ)+1)^2 := by
  constructor
  · rw [sq]
    exact_mod_cast Nat.sqrt_le a
  · exact_mod_cast Nat.lt_succ_sqrt' a

private theorem cos_sq (R j : ℕ) :
    (2*(R:ℝ) * Real.cos (angle (j+1)))^2 =
      R * (2*R + 2*R * Real.cos (angle j)) := by
  have h := Real.cos_two_mul (angle (j+1))
  rw [twice] at h
  rw [h]
  ring

private theorem sin_sq (R j : ℕ) :
    (2*(R:ℝ) * Real.sin (angle (j+1)))^2 =
      R * (2*R - 2*R * Real.cos (angle j)) := by
  rw [mul_pow,Real.sin_sq_eq_half_sub,twice]
  ring

/-- Error in units of the integer register. In particular subtraction
from the scale in the final sine never underflows. -/
theorem cosine_error (R j : ℕ) :
    0 ≤ 2*(R:ℝ) * Real.cos (angle j) - cosine R j ∧
    2*(R:ℝ) * Real.cos (angle j) - cosine R j ≤ j := by
  induction j with
  | zero => simp [angle,cosine]
  | succ j ih =>
    let A := 2*(R:ℝ) * Real.cos (angle (j+1))
    let B : ℝ := cosine R (j+1)
    have HA : 0 ≤ A := mul_nonneg (by positivity) (cos_pos _)
    have HB : 0 ≤ B := Nat.cast_nonneg _
    have sqA : A^2 = _ := cos_sq R j
    have above : (R:ℝ) ≤ A := by
      refine le_of_sq_le_sq ?_ HA
      rw [sqA]
      nlinarith [mul_nonneg (sq_nonneg (R:ℝ)) (cos_pos j)]
    have hh := root (R * (2*R + cosine R j))
    push_cast at hh
    change B^2 ≤ (R:ℝ) * (2*R + cosine R j) ∧
      (R:ℝ) * (2*R + cosine R j) < (B+1)^2 at hh
    have lo : B ≤ A := by
      refine le_of_sq_le_sq (hh.1.trans ?_) HA
      rw [sqA]
      exact mul_le_mul_of_nonneg_left (by linarith [ih.1]) (Nat.cast_nonneg _)
    change 0 ≤ A-B ∧ A-B ≤ ((j+1:ℕ) : ℝ)
    rw [Nat.cast_add,Nat.cast_one]
    refine ⟨sub_nonneg.mpr lo,?_⟩
    by_contra! bad
    have gap : (j:ℝ) < A - (B+1) := by linarith
    have prod : (R:ℝ)*j < (A+(B+1)) * (A-(B+1)) :=
      lt_of_le_of_lt (mul_le_mul_of_nonneg_right (by linarith : (R:ℝ) ≤ A+(B+1))
        (Nat.cast_nonneg _)) (mul_lt_mul_of_pos_left gap (by linarith))
    nlinarith only [prod,hh.2,sqA,mul_le_mul_of_nonneg_left ih.2 (Nat.cast_nonneg R : (0:ℝ) ≤ R)]

theorem cosine_bound (R j : ℕ) : cosine R j ≤ 2*R := by
  have h := (cosine_error R j).1
  have le := mul_le_mul_of_nonneg_left (Real.cos_le_one (angle j)) (by positivity : 0 ≤ 2*(R:ℝ))
  exact_mod_cast (show (cosine R j:ℝ) ≤ 2*R by linarith)

/-- For the sine the squared discrepancy is bounded by R times the
integer error of the previous cosine, plus the one-sided floor error. -/
private theorem sine_sq_error (R j : ℕ) :
    (sine R j : ℝ)^2 ≤ (2*(R:ℝ)*Real.sin (angle (j+1)))^2 + (R:ℝ)*j ∧
    (2*(R:ℝ)*Real.sin (angle (j+1)))^2 ≤ ((sine R j : ℝ)+1)^2 := by
  have hh := root (R * (2*R - cosine R j))
  rw [Nat.cast_mul,Nat.cast_sub (cosine_bound _ _),Nat.cast_mul,Nat.cast_ofNat] at hh
  rw [sin_sq,sine]
  have hl := mul_le_mul_of_nonneg_left (cosine_error R j).1 (Nat.cast_nonneg R : (0:ℝ) ≤ R)
  have hu := mul_le_mul_of_nonneg_left (cosine_error R j).2 (Nat.cast_nonneg R : (0:ℝ) ≤ R)
  constructor <;> linarith

private theorem scaled_error (j p : ℕ) :
    let R := scale j p
    let T := (2:ℝ)^j * 2^p
    |2*(R:ℝ)*Real.cos (angle (j+1)) - cosine R (j+1)| ≤ T ∧
    |2*(R:ℝ)*Real.sin (angle (j+1)) - sine R j| ≤ T := by
  let R := scale j p
  let T := (2:ℝ)^j * 2^p
  have hT : (2:ℝ)^j ≤ T :=
    le_mul_of_one_le_right (by positivity) (one_le_pow₀ (by norm_num))
  have hJ : (j:ℝ)+1 ≤ (2:ℝ)^j := by exact_mod_cast Nat.lt_two_pow_self (n := j)
  have h1 : 1 ≤ T := by linarith [Nat.cast_nonneg (α := ℝ) j]
  have hp : (R:ℝ)*j ≤ T^2 := by
    unfold T R scale
    push_cast
    calc
      _ ≤ (2:ℝ)^j * (2^p)^2 * 2^j :=
        mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = _ := by ring
  have hcos := cosine_error R (j+1)
  have hsin := sine_sq_error R j
  have hs : 0 ≤ 2*(R:ℝ)*Real.sin (angle (j+1)) :=
    mul_nonneg (by positivity) (sin_pos _)
  have lower : (sine R j:ℝ) ≤ 2*R*Real.sin (angle (j+1)) + T := by
    apply le_of_sq_le_sq _ (by linarith)
    nlinarith [hsin.1,mul_nonneg hs (by linarith : 0 ≤ T)]
  have upper := le_of_sq_le_sq hsin.2 (by positivity)
  refine ⟨(abs_of_nonneg hcos.1).trans_le (hcos.2.trans ?_),abs_le.mpr ⟨?_,?_⟩⟩
  · push_cast
    exact hJ.trans hT
  · linarith
  · linarith

private theorem rescale {j p M : ℕ} {a : ℝ}
    (he : |2*(scale j p : ℝ)*a - M| ≤ 2^j * 2^p) :
    |a - (((M:ℚ) / (2*scale j p) : ℚ) : ℝ)| ≤ tol p / 2 := by
  have hp : 0 < (scale j p : ℝ) := by unfold scale; positivity
  push_cast
  rw [show a - (M:ℝ) / (2*scale j p) = (2*(scale j p:ℝ)*a - M) / (2*scale j p) by
    field_simp,abs_div,abs_of_pos (by positivity : 0 < 2*(scale j p:ℝ))]
  refine (div_le_div_of_nonneg_right he (by positivity)).trans_eq ?_
  unfold scale tol
  push_cast
  field_simp

theorem input_error (j p : ℕ) :
    |Real.cos (angle (j+1)) - ((input j p).1 : ℝ)| ≤ tol p / 2 ∧
    |Real.sin (angle (j+1)) - ((input j p).2 : ℝ)| ≤ tol p / 2 := by
  obtain ⟨hc,hs⟩ := scaled_error j p
  exact ⟨rescale hc,rescale hs⟩

private theorem scalar_norm (a : ℝ) (v : ℚ) :
    ‖(a:ℂ) - v‖ = |a - (v:ℝ)| := by
  rw [← Complex.ofReal_ratCast,← Complex.ofReal_sub,Complex.norm_real,Real.norm_eq_abs]

/-- Operator-norm input certification. No approximation to π or a
trigonometric function is needed in the finite generator. -/
theorem near (j p : ℕ) :
    ‖op (rot (angle (j+1))) - matrix (input j p)‖ ≤ tol p := by
  have form (a : ℝ) : op (rot a) =
      (Real.cos a : ℂ) • (1 : Qubit →L[ℂ] Qubit) + (Real.sin a : ℂ) • op J := by
    ext x b
    rfl
  have hI : ‖(1 : Qubit →L[ℂ] Qubit)‖ ≤ 1 :=
    (LinearIsometryEquiv.refl ℂ Qubit).toLinearIsometry.norm_toContinuousLinearMap_le
  have hJ : ‖op J‖ ≤ 1 := J.toLinearIsometry.norm_toContinuousLinearMap_le
  obtain ⟨hc,hs⟩ := input_error j p
  rw [form,matrix,add_sub_add_comm]
  erw [← sub_smul _ _ (1 : Qubit →L[ℂ] Qubit),← sub_smul _ _ (op J)]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul,norm_smul,scalar_norm,scalar_norm]
  exact (add_le_add ((mul_le_of_le_one_right (abs_nonneg _) hI).trans hc)
    ((mul_le_of_le_one_right (abs_nonneg _) hJ).trans hs)).trans_eq (by ring)

/-- Convert a little-endian bit number to the number of halvings. -/
theorem index_angle {b : ℕ} (i : Fin (b+1)) :
    weights b i / 2 = angle (b-i.val+1) := by
  have h : (2:ℝ)^(b+1) = 2^i.val * 2^(b-i.val+1) := by
    rw [← pow_add,show i.val + (b-i.val+1) = b+1 by omega]
  rw [weights,angle,h,pow_succ _ (b-i.val+1)]
  field_simp

theorem near_bit {b : ℕ} (i : Fin (b+1)) (p : ℕ) :
    ‖op (rot (weights b i/2)) - matrix (input (b-i.val) p)‖ ≤ tol p := by
  rw [index_angle]
  exact near _ _

end
end Fourier.CliffordT.Synthesis.Target
